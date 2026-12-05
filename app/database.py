import json, math, time
import numpy as np
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional
from app.config import settings
from app.models import MarketRegime, PredictionRecord, Scoreboard, Signal, TradeRecord


def _decode_payload_json(raw_payload):
    """Decode persisted JSON without letting one malformed row break a report."""
    try:
        payload = json.loads(raw_payload)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _parse_market_regime(raw):
    if isinstance(raw, MarketRegime):
        return raw

    try:
        return MarketRegime(raw)
    except ValueError:
        try:
            return MarketRegime[raw]
        except KeyError:
            raise ValueError(
                f"Unknown MarketRegime value: {raw!r}"
            ) from None


def _validate_prediction_timestamp_pair(
    timestamp_iso: str, epoch_ts: float, *, context: str = "prediction"
) -> None:
    """Reject prediction timestamps that do not describe the same UTC second.

    timestamp_iso is intentionally rendered to whole seconds. epoch_ts retains
    sub-second precision, so a valid pair differs by less than one second.
    """
    try:
        parsed = datetime.strptime(
            str(timestamp_iso), "%Y-%m-%d %H:%M:%S UTC"
        ).replace(tzinfo=timezone.utc)
        epoch_value = float(epoch_ts)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Prediction timestamp integrity failure [{context}]: "
            "invalid UTC timestamp pair"
        ) from exc

    if not math.isfinite(epoch_value):
        raise ValueError(
            f"Prediction timestamp integrity failure [{context}]: "
            "epoch_ts must be finite"
        )

    difference = abs(epoch_value - parsed.timestamp())
    if difference >= 1.0:
        raise ValueError(
            f"Prediction timestamp integrity failure [{context}]: "
            f"timestamp_iso={str(timestamp_iso)!r}, "
            f"epoch_ts={epoch_value:.6f}, "
            f"timestamp_epoch={parsed.timestamp():.6f}, "
            f"difference={difference:.3f} seconds; refusing to persist"
        )

class PredictionLedger:
    """Prediction and trade ledger backed exclusively by Supabase PostgreSQL."""

    def __init__(self):
        self.database_url = settings.database_url
        if not self.database_url:
            raise RuntimeError(
                "DATABASE_URL is required. SATSIGNAL will not fall back to local or in-memory storage."
            )
        self._engine_weights_cache = None
        self._engine_weights_cache_ts = 0.0
        self._forecast_calibration_cache = None
        self._forecast_calibration_cache_ts = 0.0
        self._init_db()

    def _connect(self):
        from app.postgres_compat import connect
        return connect(self.database_url)

    @contextmanager
    def _connection(self, immediate: bool = False):
        conn = self._connect()
        try:
            if immediate:
                # Serialize settlement reconciliation across workers.
                conn.execute("SELECT pg_advisory_xact_lock(hashtext('satsignal-settlement'))")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id BIGSERIAL PRIMARY KEY,
                    contract_ticker TEXT NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    strike_price DOUBLE PRECISION NOT NULL,
                    btc_price_at_pred DOUBLE PRECISION NOT NULL,
                    seconds_remaining DOUBLE PRECISION NOT NULL,
                    main_signal TEXT NOT NULL,
                    early_signal TEXT NOT NULL,
                    final_signal TEXT NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL,
                    up_prob DOUBLE PRECISION NOT NULL,
                    down_prob DOUBLE PRECISION NOT NULL,
                    regime TEXT NOT NULL,
                    settled INTEGER NOT NULL DEFAULT 0,
                    settlement_source TEXT,
                    settlement_price DOUBLE PRECISION,
                    actual_outcome TEXT,
                    final_won INTEGER,
                    main_won INTEGER,
                    early_won INTEGER,
                    is_official_lock INTEGER NOT NULL DEFAULT 0,
                    brti_cohort TEXT NOT NULL DEFAULT 'UNKNOWN',
                    brti_side_at_lock TEXT,
                    spot_side_at_lock TEXT
                );
                CREATE TABLE IF NOT EXISTS forecast_locks (
                    id BIGSERIAL UNIQUE,
                    contract_ticker TEXT PRIMARY KEY,
                    timestamp_iso TEXT NOT NULL,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    signal TEXT NOT NULL CHECK (signal IN ('UP','DOWN')),
                    confidence DOUBLE PRECISION NOT NULL,
                    up_prob DOUBLE PRECISION NOT NULL,
                    down_prob DOUBLE PRECISION NOT NULL,
                    forecast_mode TEXT NOT NULL DEFAULT 'OFFICIAL_BRTI',
                    kalshi_yes_probability DOUBLE PRECISION,
                    strike_price DOUBLE PRECISION NOT NULL,
                    btc_price_at_lock DOUBLE PRECISION NOT NULL,
                    settled INTEGER NOT NULL DEFAULT 0,
                    settlement_source TEXT,
                    settlement_price DOUBLE PRECISION,
                    actual_outcome TEXT,
                    won INTEGER
                );
                CREATE TABLE IF NOT EXISTS verified_contract_settlements (
                    id BIGSERIAL PRIMARY KEY,
                    contract_ticker TEXT NOT NULL UNIQUE,
                    actual_outcome TEXT NOT NULL CHECK (actual_outcome IN ('UP','DOWN')),
                    settlement_price DOUBLE PRECISION,
                    settlement_source TEXT NOT NULL,
                    settled_at_epoch DOUBLE PRECISION NOT NULL
                );
                CREATE TABLE IF NOT EXISTS prediction_observations (
                    id BIGSERIAL PRIMARY KEY,
                    contract_ticker TEXT NOT NULL,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    seconds_remaining DOUBLE PRECISION NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoint_predictions (
                    id BIGSERIAL PRIMARY KEY,
                    contract_ticker TEXT NOT NULL,
                    checkpoint_type TEXT NOT NULL CHECK (
                        checkpoint_type IN ('PRIMARY_10M','CONFIRM_7M','BACKUP_5M','REVERSAL_WARNING')
                    ),
                    timestamp_iso TEXT NOT NULL,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    strike_price DOUBLE PRECISION NOT NULL,
                    btc_price_at_pred DOUBLE PRECISION NOT NULL,
                    seconds_remaining DOUBLE PRECISION NOT NULL,
                    signal TEXT NOT NULL CHECK (signal IN ('UP','DOWN','WAIT')),
                    confidence DOUBLE PRECISION NOT NULL,
                    up_prob DOUBLE PRECISION NOT NULL,
                    down_prob DOUBLE PRECISION NOT NULL,
                    status TEXT NOT NULL,
                    reference_signal TEXT,
                    rationale TEXT NOT NULL,
                    settled INTEGER NOT NULL DEFAULT 0,
                    settlement_source TEXT,
                    settlement_price DOUBLE PRECISION,
                    actual_outcome TEXT,
                    won INTEGER,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE (contract_ticker, checkpoint_type)
                );
                CREATE TABLE IF NOT EXISTS early_engine_checkpoints (
                    id BIGSERIAL PRIMARY KEY,
                    contract_ticker TEXT NOT NULL UNIQUE,
                    timestamp_iso TEXT NOT NULL,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    seconds_remaining DOUBLE PRECISION NOT NULL,
                    strike_price DOUBLE PRECISION NOT NULL,
                    signal TEXT NOT NULL CHECK (signal IN ('UP','DOWN','WAIT')),
                    confidence DOUBLE PRECISION NOT NULL,
                    up_prob DOUBLE PRECISION NOT NULL,
                    down_prob DOUBLE PRECISION NOT NULL,
                    settled INTEGER NOT NULL DEFAULT 0,
                    settlement_source TEXT,
                    settlement_price DOUBLE PRECISION,
                    actual_outcome TEXT,
                    won INTEGER
                );
                CREATE TABLE IF NOT EXISTS absorption_reversal_observations (
                    id BIGSERIAL PRIMARY KEY,
                    contract_ticker TEXT NOT NULL,
                    observation_bucket BIGINT NOT NULL,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    seconds_remaining DOUBLE PRECISION NOT NULL,
                    strike_price DOUBLE PRECISION NOT NULL,
                    classification TEXT NOT NULL,
                    signal TEXT NOT NULL CHECK (signal IN ('UP','DOWN')),
                    strength DOUBLE PRECISION NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL,
                    reversal_confirmed INTEGER NOT NULL DEFAULT 0,
                    settled INTEGER NOT NULL DEFAULT 0,
                    settlement_source TEXT,
                    actual_outcome TEXT,
                    direction_correct INTEGER,
                    payload_json TEXT NOT NULL,
                    UNIQUE (contract_ticker, observation_bucket)
                );
                CREATE TABLE IF NOT EXISTS settlement_win_radar_observations (
                    id BIGSERIAL PRIMARY KEY, contract_ticker TEXT NOT NULL,
                    observation_bucket BIGINT NOT NULL, epoch_ts DOUBLE PRECISION NOT NULL,
                    seconds_remaining DOUBLE PRECISION NOT NULL, strike_price DOUBLE PRECISION NOT NULL,
                    brti_price DOUBLE PRECISION NOT NULL, up_probability DOUBLE PRECISION NOT NULL,
                    down_probability DOUBLE PRECISION NOT NULL, signal TEXT NOT NULL CHECK (signal IN ('UP','DOWN','WAIT')),
                    evidence_quality DOUBLE PRECISION NOT NULL, status TEXT NOT NULL,
                    settled INTEGER NOT NULL DEFAULT 0, settlement_source TEXT, actual_outcome TEXT,
                    direction_correct INTEGER, brier_score DOUBLE PRECISION, payload_json TEXT NOT NULL,
                    UNIQUE (contract_ticker, observation_bucket)
                );
                CREATE TABLE IF NOT EXISTS trades (
                    id BIGSERIAL PRIMARY KEY,
                    mode TEXT NOT NULL,
                    contract_ticker TEXT NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    side TEXT NOT NULL,
                    contracts INTEGER NOT NULL,
                    entry_price DOUBLE PRECISION NOT NULL,
                    quote_source TEXT NOT NULL DEFAULT 'KALSHI_LIVE_BOOK',
                    fee_paid DOUBLE PRECISION NOT NULL,
                    fair_prob_at_entry DOUBLE PRECISION NOT NULL,
                    net_edge DOUBLE PRECISION NOT NULL,
                    status TEXT NOT NULL,
                    pnl_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    notes TEXT NOT NULL DEFAULT '',
                    settled_at TEXT
                );
                CREATE TABLE IF NOT EXISTS multi_exchange_reference (
                    id BIGSERIAL PRIMARY KEY,
                    epoch_ts DOUBLE PRECISION NOT NULL,
                    contract_ticker TEXT NOT NULL,
                    strike_price DOUBLE PRECISION,
                    primary_spot_price DOUBLE PRECISION,
                    primary_spot_age_seconds DOUBLE PRECISION,
                    official_brti_price DOUBLE PRECISION,
                    official_brti_age_seconds DOUBLE PRECISION,
                    reference_price DOUBLE PRECISION,
                    reference_status TEXT NOT NULL,
                    usd_venue_count INTEGER NOT NULL DEFAULT 0,
                    included_venues_json TEXT NOT NULL DEFAULT '[]',
                    outlier_venues_json TEXT NOT NULL DEFAULT '[]',
                    venues_json TEXT NOT NULL DEFAULT '[]',
                    bid_depth_25bps DOUBLE PRECISION,
                    ask_depth_25bps DOUBLE PRECISION,
                    imbalance DOUBLE PRECISION,
                    ref_vs_primary_bps DOUBLE PRECISION,
                    ref_vs_brti_bps DOUBLE PRECISION,
                    primary_vs_brti_bps DOUBLE PRECISION,
                    reference_vs_strike_bps DOUBLE PRECISION
                );
                CREATE INDEX IF NOT EXISTS idx_pred_ticker ON predictions(contract_ticker);
                CREATE INDEX IF NOT EXISTS idx_pred_settled ON predictions(settled);
                CREATE INDEX IF NOT EXISTS idx_observation_contract_epoch ON prediction_observations(contract_ticker, epoch_ts);
                CREATE INDEX IF NOT EXISTS idx_checkpoint_contract_epoch ON checkpoint_predictions(contract_ticker, epoch_ts);
                CREATE INDEX IF NOT EXISTS idx_checkpoint_unsettled ON checkpoint_predictions(settled);
                CREATE INDEX IF NOT EXISTS idx_early_engine_checkpoints_unsettled ON early_engine_checkpoints(settled);
                CREATE INDEX IF NOT EXISTS idx_absorption_contract_epoch ON absorption_reversal_observations(contract_ticker, epoch_ts);
                CREATE INDEX IF NOT EXISTS idx_absorption_unsettled ON absorption_reversal_observations(settled);
                CREATE INDEX IF NOT EXISTS idx_win_radar_contract_epoch ON settlement_win_radar_observations(contract_ticker, epoch_ts);
                CREATE INDEX IF NOT EXISTS idx_win_radar_unsettled ON settlement_win_radar_observations(settled);
                -- Cover the settled radar statistics scan and its contract/time ordering.
                -- The partial predicate excludes pending rows and INCLUDE keeps the metric
                -- columns available for PostgreSQL index-only scans when visibility permits.
                CREATE INDEX IF NOT EXISTS idx_win_radar_settled_stats
                ON settlement_win_radar_observations(settlement_source, contract_ticker, epoch_ts, seconds_remaining)
                INCLUDE (signal, brier_score, direction_correct, actual_outcome)
                WHERE settled = 1 AND actual_outcome IN ('UP','DOWN');
                CREATE INDEX IF NOT EXISTS idx_trades_ticker ON trades(contract_ticker);
                CREATE INDEX IF NOT EXISTS idx_multi_ref_epoch ON multi_exchange_reference(epoch_ts);
                CREATE INDEX IF NOT EXISTS idx_multi_ref_contract ON multi_exchange_reference(contract_ticker);
            """)
            prediction_columns = {row["name"] for row in conn.execute("SELECT column_name AS name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ?", ("predictions",)).fetchall()}
            if "brti_cohort" not in prediction_columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN brti_cohort TEXT NOT NULL DEFAULT 'UNKNOWN'")
            if "brti_side_at_lock" not in prediction_columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN brti_side_at_lock TEXT")
            if "spot_side_at_lock" not in prediction_columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN spot_side_at_lock TEXT")
            if "is_official_lock" not in prediction_columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN is_official_lock INTEGER NOT NULL DEFAULT 0")
                # Keep all historical snapshots, but designate only the latest
                # existing record for each contract as the legacy scoreboard representative.
                conn.execute("""
                    UPDATE predictions SET is_official_lock = 1
                    WHERE id IN (
                        SELECT MAX(id) FROM predictions GROUP BY contract_ticker
                    )
                """)
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_one_official_prediction_per_contract
                ON predictions(contract_ticker) WHERE is_official_lock = 1
            """)
            trade_columns = {row["name"] for row in conn.execute("SELECT column_name AS name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ?", ("trades",)).fetchall()}
            if "settled_at" not in trade_columns:
                conn.execute("ALTER TABLE trades ADD COLUMN settled_at TEXT")
            forecast_columns = {row["name"] for row in conn.execute("SELECT column_name AS name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ?", ("forecast_locks",)).fetchall()}
            if "settled" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN settled INTEGER NOT NULL DEFAULT 0")
            if "settlement_source" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN settlement_source TEXT")
            if "settlement_price" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN settlement_price DOUBLE PRECISION")
            if "actual_outcome" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN actual_outcome TEXT")
            if "won" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN won INTEGER")
            if "forecast_mode" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN forecast_mode TEXT NOT NULL DEFAULT 'OFFICIAL_BRTI'")
            if "kalshi_yes_probability" not in forecast_columns:
                conn.execute("ALTER TABLE forecast_locks ADD COLUMN kalshi_yes_probability DOUBLE PRECISION")
            reference_columns = {row["name"] for row in conn.execute("SELECT column_name AS name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ?", ("multi_exchange_reference",)).fetchall()}
            if "primary_spot_age_seconds" not in reference_columns:
                conn.execute("ALTER TABLE multi_exchange_reference ADD COLUMN primary_spot_age_seconds DOUBLE PRECISION")
            if "official_brti_age_seconds" not in reference_columns:
                conn.execute("ALTER TABLE multi_exchange_reference ADD COLUMN official_brti_age_seconds DOUBLE PRECISION")
            if "reference_vs_strike_bps" not in reference_columns:
                conn.execute("ALTER TABLE multi_exchange_reference ADD COLUMN reference_vs_strike_bps DOUBLE PRECISION")


    def get_storage_health(self) -> dict:
        """Report the live Supabase PostgreSQL connection and ledger row counts."""
        try:
            with self._connection() as conn:
                conn.execute("SELECT 1").fetchone()
                # Keep exact row counts, but fetch them in one round trip rather
                # than issuing eight sequential COUNT queries over the network.
                count_rows = conn.execute(
                    """SELECT 'predictions' AS table_name, COUNT(*) AS row_count FROM predictions
                       UNION ALL SELECT 'prediction_observations', COUNT(*) FROM prediction_observations
                       UNION ALL SELECT 'checkpoint_predictions', COUNT(*) FROM checkpoint_predictions
                       UNION ALL SELECT 'early_engine_checkpoints', COUNT(*) FROM early_engine_checkpoints
                       UNION ALL SELECT 'absorption_reversal_observations', COUNT(*) FROM absorption_reversal_observations
                       UNION ALL SELECT 'settlement_win_radar_observations', COUNT(*) FROM settlement_win_radar_observations
                       UNION ALL SELECT 'forecast_locks', COUNT(*) FROM forecast_locks
                       UNION ALL SELECT 'trades', COUNT(*) FROM trades
                       UNION ALL SELECT 'multi_exchange_reference', COUNT(*) FROM multi_exchange_reference"""
                ).fetchall()
                counts = {row["table_name"]: int(row["row_count"]) for row in count_rows}
            return {
                "status": "HEALTHY",
                "storage_type": "POSTGRESQL",
                "provider": "SUPABASE",
                "database_file_exists": None,
                "database_size_bytes": None,
                "journal_mode": None,
                "integrity_check": "not_applicable",
                "connection_check": "ok",
                "record_counts": counts,
            }
        except Exception as exc:
            return {
                "status": "UNAVAILABLE",
                "storage_type": "POSTGRESQL",
                "provider": "SUPABASE",
                "database_file_exists": None,
                "integrity_check": "ERROR",
                "connection_check": "failed",
                "error_type": type(exc).__name__,
            }

    def record_early_engine_checkpoint(
        self, *, contract_ticker: str, timestamp_iso: str, epoch_ts: float,
        seconds_remaining: float, strike_price: float, signal: str,
        confidence: float, up_prob: float, down_prob: float,
    ) -> int:
        """Persist one immutable Early Engine checkpoint for an official contract."""
        if not str(contract_ticker).startswith("KXBTC15M"):
            raise ValueError("Early Engine checkpoints require an official KXBTC15M ticker")
        if signal not in ("UP", "DOWN", "WAIT"):
            raise ValueError("Early Engine signal must be UP, DOWN, or WAIT")
        numeric = {
            "epoch_ts": epoch_ts, "seconds_remaining": seconds_remaining,
            "strike_price": strike_price, "confidence": confidence,
            "up_prob": up_prob, "down_prob": down_prob,
        }
        for name, value in numeric.items():
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid Early Engine checkpoint {name}") from None
            if not math.isfinite(number):
                raise ValueError(f"Invalid Early Engine checkpoint {name}")
            numeric[name] = number
        if numeric["seconds_remaining"] < 0 or numeric["strike_price"] <= 0:
            raise ValueError("Early Engine checkpoint strike and time are invalid")
        if not 0.0 <= numeric["confidence"] <= 100.0:
            raise ValueError("Early Engine confidence must be between 0 and 100")
        if not 0.0 <= numeric["up_prob"] <= 1.0 or not 0.0 <= numeric["down_prob"] <= 1.0:
            raise ValueError("Early Engine probabilities must be between 0 and 1")
        if abs(numeric["up_prob"] + numeric["down_prob"] - 1.0) > 0.02:
            raise ValueError("Early Engine probabilities must sum to approximately 1")
        _validate_prediction_timestamp_pair(
            timestamp_iso, numeric["epoch_ts"],
            context="early_engine_checkpoint input",
        )
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO early_engine_checkpoints (
                    contract_ticker, timestamp_iso, epoch_ts, seconds_remaining,
                    strike_price, signal, confidence, up_prob, down_prob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (contract_ticker) DO NOTHING""",
                (contract_ticker, timestamp_iso, numeric["epoch_ts"],
                 numeric["seconds_remaining"], numeric["strike_price"], signal,
                 numeric["confidence"], numeric["up_prob"], numeric["down_prob"]),
            )
            row = conn.execute(
                "SELECT id FROM early_engine_checkpoints WHERE contract_ticker = ?",
                (contract_ticker,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Early Engine checkpoint insert could not be verified")
            return int(row["id"])

    def record_multi_exchange_reference(self, epoch_ts: float, contract_ticker: str, strike_price: Optional[float], primary_spot_price: Optional[float], official_brti_price: Optional[float], snapshot: dict) -> int:
        reference_price = snapshot.get("reference_price")
        def bps(a, b):
            return round((float(a) - float(b)) / float(b) * 10000.0, 4) if a is not None and b is not None and float(b) > 0 else None
        venue_details = [
            {
                "venue": v.get("venue"), "quote": v.get("quote"), "status": v.get("status"),
                "mid": v.get("mid"), "spread_bps": v.get("spread_bps"),
                "imbalance": v.get("imbalance"), "bid_depth_25bps": v.get("bid_depth_25bps"),
                "ask_depth_25bps": v.get("ask_depth_25bps"), "age_seconds": v.get("age_seconds"),
                "trade_flow": v.get("trade_flow"),
            }
            for v in snapshot.get("venues", [])
        ]
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO multi_exchange_reference (
                    epoch_ts, contract_ticker, strike_price, primary_spot_price, primary_spot_age_seconds,
                    official_brti_price, official_brti_age_seconds, reference_price, reference_status, usd_venue_count, included_venues_json,
                    outlier_venues_json, venues_json, bid_depth_25bps, ask_depth_25bps, imbalance,
                    ref_vs_primary_bps, ref_vs_brti_bps, primary_vs_brti_bps, reference_vs_strike_bps
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    epoch_ts, contract_ticker, strike_price, primary_spot_price, snapshot.get("primary_spot_age_seconds"),
                    official_brti_price, snapshot.get("official_brti_age_seconds"), reference_price,
                    snapshot.get("status", "UNAVAILABLE"), int(snapshot.get("usd_venue_count_live", 0)),
                    json.dumps(snapshot.get("included_venues", [])), json.dumps(snapshot.get("outlier_venues", [])),
                    json.dumps(venue_details), snapshot.get("consolidated_bid_depth_usd_within_25bps"),
                    snapshot.get("consolidated_ask_depth_usd_within_25bps"), snapshot.get("consolidated_imbalance"),
                    bps(reference_price, primary_spot_price), bps(reference_price, official_brti_price),
                    bps(primary_spot_price, official_brti_price), bps(reference_price, strike_price),
                ),
            )
            return int(cur.lastrowid)

    def get_multi_exchange_reference_history(self, limit: int = 200) -> List[dict]:
        limit = max(1, min(int(limit), 5000))
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM multi_exchange_reference ORDER BY epoch_ts DESC LIMIT ?", (limit,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["included_venues"] = json.loads(item.pop("included_venues_json") or "[]")
            item["outlier_venues"] = json.loads(item.pop("outlier_venues_json") or "[]")
            item["venues"] = json.loads(item.pop("venues_json") or "[]")
            result.append(item)
        return result

    def record_forecast_lock(self, lock: dict) -> dict:
        """Create one immutable Engine F research lock per official contract."""
        signal = str(lock.get("signal", "WAIT"))
        if signal not in ("UP", "DOWN"):
            raise ValueError("Only directional Engine F forecasts can be locked")
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO forecast_locks (
                    contract_ticker, timestamp_iso, epoch_ts, signal, confidence,
                    up_prob, down_prob, forecast_mode, kalshi_yes_probability,
                    strike_price, btc_price_at_lock
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (contract_ticker) DO NOTHING""",
                (
                    lock["contract_ticker"], lock["timestamp_iso"], lock["epoch_ts"],
                    signal, lock["confidence"], lock["up_prob"], lock["down_prob"],
                    lock.get("forecast_mode", "OFFICIAL_BRTI"),
                    lock.get("kalshi_yes_probability"),
                    lock["strike_price"], lock["btc_price_at_lock"],
                ),
            )
            row = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ?",
                (lock["contract_ticker"],),
            ).fetchone()
        if row is None:
            raise RuntimeError("Engine F lock could not be verified after insert")
        return dict(row)

    def get_forecast_lock(self, contract_ticker: str) -> Optional[dict]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ?",
                (contract_ticker,),
            ).fetchone()
        return dict(row) if row else None

    def record_prediction(self, rec: PredictionRecord) -> int:
        """Persist one official prediction only when both timestamps agree."""
        _validate_prediction_timestamp_pair(
            rec.timestamp_iso, rec.epoch_ts, context="prediction input"
        )
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO predictions (
                    contract_ticker, timestamp_iso, epoch_ts, strike_price,
                    btc_price_at_pred, seconds_remaining, main_signal, early_signal,
                    final_signal, confidence, up_prob, down_prob, regime, is_official_lock,
                    brti_cohort, brti_side_at_lock, spot_side_at_lock
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?) ON CONFLICT DO NOTHING""",
                (rec.contract_ticker, rec.timestamp_iso, rec.epoch_ts, rec.strike_price,
                 rec.btc_price_at_pred, rec.seconds_remaining, rec.main_signal.value,
                 rec.early_signal.value, rec.final_signal.value, rec.confidence,
                 rec.up_prob, rec.down_prob, rec.regime.value, rec.brti_cohort,
                 rec.brti_side_at_lock, rec.spot_side_at_lock),
            )
            if cur.rowcount:
                prediction_id = int(cur.lastrowid)
                stored = conn.execute(
                    "SELECT timestamp_iso, epoch_ts FROM predictions WHERE id = ?",
                    (prediction_id,),
                ).fetchone()
                if stored is None:
                    raise RuntimeError(
                        "Prediction timestamp integrity failure: inserted row could not be read back"
                    )
                _validate_prediction_timestamp_pair(
                    stored["timestamp_iso"], stored["epoch_ts"],
                    context="prediction database readback",
                )
                if (
                    stored["timestamp_iso"] != rec.timestamp_iso
                    or abs(float(stored["epoch_ts"]) - float(rec.epoch_ts)) > 1e-6
                ):
                    raise RuntimeError(
                        "Prediction timestamp integrity failure: database changed "
                        "timestamp values during insert; transaction rolled back"
                    )
                return prediction_id
            existing = conn.execute(
                "SELECT id FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1",
                (rec.contract_ticker,),
            ).fetchone()
            return int(existing["id"]) if existing else 0


    def get_brti_cohort_performance(self) -> List[dict]:
        """Return settled directional lock accuracy grouped by BRTI/spot alignment at lock time."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT brti_cohort, COUNT(*) AS settled,
                   SUM(CASE WHEN final_won = 1 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN final_won = 0 THEN 1 ELSE 0 END) AS losses
                   FROM predictions
                   WHERE is_official_lock = 1 AND settled = 1
                     AND final_signal IN ('UP', 'DOWN') AND final_won IS NOT NULL
                   GROUP BY brti_cohort ORDER BY brti_cohort"""
            ).fetchall()
        return [
            {"cohort": r["brti_cohort"], "settled": int(r["settled"]),
             "wins": int(r["wins"] or 0), "losses": int(r["losses"] or 0),
             "accuracy_pct": round((int(r["wins"] or 0) / int(r["settled"])) * 100.0, 2)
                 if int(r["settled"]) else None}
            for r in rows
        ]

    def get_brti_cohort_report(self) -> dict:
        """Compare settled BRTI cohorts with the overall official directional-lock baseline."""
        cohorts = self.get_brti_cohort_performance()
        with self._connection() as conn:
            row = conn.execute(
                """SELECT COUNT(*) AS settled,
                   SUM(CASE WHEN final_won = 1 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN final_won = 0 THEN 1 ELSE 0 END) AS losses
                   FROM predictions
                   WHERE is_official_lock = 1 AND settled = 1
                     AND final_signal IN ('UP', 'DOWN') AND final_won IS NOT NULL"""
            ).fetchone()
        settled = int(row["settled"] or 0)
        wins = int(row["wins"] or 0)
        baseline_accuracy = round(wins / settled * 100.0, 2) if settled else None
        with self._connection() as conn:
            paired = conn.execute(
                """SELECT COUNT(*) AS paired_count,
                          SUM(CASE WHEN brti_side_at_lock = actual_outcome THEN 1 ELSE 0 END) AS brti_hits,
                          SUM(CASE WHEN spot_side_at_lock = actual_outcome THEN 1 ELSE 0 END) AS spot_hits
                   FROM predictions
                   WHERE is_official_lock = 1 AND settled = 1
                     AND actual_outcome IN ('UP', 'DOWN')
                     AND brti_side_at_lock IN ('UP', 'DOWN')
                     AND spot_side_at_lock IN ('UP', 'DOWN')"""
            ).fetchone()
        paired_count = int(paired["paired_count"] or 0)
        brti_hits = int(paired["brti_hits"] or 0)
        spot_hits = int(paired["spot_hits"] or 0)
        # Conservative reporting gate only: never changes forecasts or trading weights.
        min_descriptive_sample = 30
        paired_comparison = {
            "sample_size": paired_count,
            "sample_status": "SUFFICIENT_FOR_DESCRIPTIVE_REVIEW" if paired_count >= min_descriptive_sample else "LIMITED_SAMPLE",
            "minimum_descriptive_sample": min_descriptive_sample,
            "brti": {
                "correct": brti_hits,
                "incorrect": paired_count - brti_hits,
                "accuracy_pct": round(brti_hits / paired_count * 100.0, 2) if paired_count else None,
            },
            "spot": {
                "correct": spot_hits,
                "incorrect": paired_count - spot_hits,
                "accuracy_pct": round(spot_hits / paired_count * 100.0, 2) if paired_count else None,
            },
            "brti_minus_spot_pct_points": (
                round((brti_hits - spot_hits) / paired_count * 100.0, 2)
                if paired_count else None
            ),
            "note": "Paired settled locks only; descriptive comparison, not proof of predictive lift.",
        }
        for cohort in cohorts:
            cohort["sample_status"] = (
                "SUFFICIENT_FOR_DESCRIPTIVE_REVIEW"
                if cohort["settled"] >= min_descriptive_sample else "LIMITED_SAMPLE"
            )
            cohort["minimum_descriptive_sample"] = min_descriptive_sample
            cohort["vs_baseline_pct_points"] = (
                round(cohort["accuracy_pct"] - baseline_accuracy, 2)
                if baseline_accuracy is not None else None
            )
        return {
            "baseline": {
                "settled": settled, "wins": wins,
                "losses": int(row["losses"] or 0),
                "accuracy_pct": baseline_accuracy,
            },
            "cohorts": cohorts,
            "brti_vs_spot": paired_comparison,
            "interpretation": "Descriptive only; 30 observations is a reporting threshold, not statistical significance or proof of predictive lift.",
        }

    def has_official_prediction_lock(self, contract_ticker: str) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1",
                (contract_ticker,),
            ).fetchone()
            return row is not None

    def record_prediction_observation(self, contract_ticker: str, epoch_ts: float, seconds_remaining: float, payload: dict) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                "INSERT INTO prediction_observations (contract_ticker, epoch_ts, seconds_remaining, payload_json) VALUES (?, ?, ?, ?)",
                (contract_ticker, epoch_ts, seconds_remaining, json.dumps(payload, default=lambda value: getattr(value, "value", str(value)))),
            )
            return int(cur.lastrowid)

    def get_recent_prediction_observations(self, limit: int = 100, contract_ticker: Optional[str] = None) -> List[dict]:
        with self._connection() as conn:
            if contract_ticker:
                rows = conn.execute(
                    "SELECT * FROM prediction_observations WHERE contract_ticker = ? ORDER BY epoch_ts DESC LIMIT ?",
                    (contract_ticker, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM prediction_observations ORDER BY epoch_ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json") or "{}")
                result.append(item)
            return result


    def record_checkpoint_prediction(
        self,
        *,
        contract_ticker: str,
        checkpoint_type: str,
        timestamp_iso: str,
        epoch_ts: float,
        strike_price: float,
        btc_price_at_pred: float,
        seconds_remaining: float,
        signal: str,
        confidence: float,
        up_prob: float,
        down_prob: float,
        status: str,
        reference_signal: Optional[str] = None,
        rationale: str = "",
        payload: Optional[dict] = None,
    ) -> dict:
        allowed_types = {"PRIMARY_10M", "CONFIRM_7M", "BACKUP_5M", "REVERSAL_WARNING"}
        if not contract_ticker.startswith("KXBTC15M"):
            raise ValueError("Checkpoint records require an official KXBTC15M contract ticker")
        if checkpoint_type not in allowed_types:
            raise ValueError("Unsupported checkpoint type")
        if signal not in ("UP", "DOWN", "WAIT"):
            raise ValueError("Checkpoint signal must be UP, DOWN, or WAIT")
        if reference_signal is not None and reference_signal not in ("UP", "DOWN", "WAIT"):
            raise ValueError("Invalid checkpoint reference signal")
        numeric = {
            "epoch_ts": epoch_ts, "strike_price": strike_price,
            "btc_price_at_pred": btc_price_at_pred, "seconds_remaining": seconds_remaining,
            "confidence": confidence, "up_prob": up_prob, "down_prob": down_prob,
        }
        for name, value in numeric.items():
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid checkpoint {name}") from None
            if not math.isfinite(number):
                raise ValueError(f"Invalid checkpoint {name}")
            numeric[name] = number
        if numeric["strike_price"] <= 0 or numeric["btc_price_at_pred"] <= 0 or numeric["seconds_remaining"] < 0:
            raise ValueError("Checkpoint prices must be positive and seconds remaining non-negative")
        if not 0.0 <= numeric["confidence"] <= 100.0:
            raise ValueError("Checkpoint confidence must be between 0 and 100")
        if not 0.0 <= numeric["up_prob"] <= 1.0 or not 0.0 <= numeric["down_prob"] <= 1.0:
            raise ValueError("Checkpoint probabilities must be between 0 and 1")
        if abs(numeric["up_prob"] + numeric["down_prob"] - 1.0) > 0.02:
            raise ValueError("Checkpoint probabilities must sum to approximately 1")
        if not timestamp_iso or not status:
            raise ValueError("Checkpoint timestamp and status are required")

        with self._connection() as conn:
            conn.execute(
                """INSERT INTO checkpoint_predictions (
                    contract_ticker, checkpoint_type, timestamp_iso, epoch_ts,
                    strike_price, btc_price_at_pred, seconds_remaining, signal,
                    confidence, up_prob, down_prob, status, reference_signal,
                    rationale, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (contract_ticker, checkpoint_type) DO NOTHING""",
                (
                    contract_ticker, checkpoint_type, timestamp_iso, numeric["epoch_ts"],
                    numeric["strike_price"], numeric["btc_price_at_pred"], numeric["seconds_remaining"],
                    signal, numeric["confidence"], numeric["up_prob"], numeric["down_prob"],
                    status, reference_signal, rationale,
                    json.dumps(payload or {}, default=lambda value: getattr(value, "value", str(value))),
                ),
            )
            row = conn.execute(
                "SELECT * FROM checkpoint_predictions WHERE contract_ticker = ? AND checkpoint_type = ?",
                (contract_ticker, checkpoint_type),
            ).fetchone()
            return self._checkpoint_row_to_dict(row)

    @staticmethod
    def _checkpoint_row_to_dict(row) -> dict:
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json") or "{}")
        item["settled"] = bool(item.get("settled"))
        if item.get("won") is not None:
            item["won"] = bool(item["won"])
        return item

    def get_checkpoint_predictions(
        self, contract_ticker: Optional[str] = None, limit: int = 20
    ) -> List[dict]:
        with self._connection() as conn:
            if contract_ticker:
                rows = conn.execute(
                    """SELECT * FROM checkpoint_predictions
                       WHERE contract_ticker = ? ORDER BY epoch_ts ASC LIMIT ?""",
                    (contract_ticker, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM checkpoint_predictions ORDER BY epoch_ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._checkpoint_row_to_dict(row) for row in rows]

    def get_checkpoint_scoreboard(self) -> List[dict]:
        """Score checkpoint directions only against verified Kalshi settlements."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT checkpoint_type,
                          COUNT(*) AS total,
                          SUM(CASE WHEN signal = 'WAIT' THEN 1 ELSE 0 END) AS passes,
                          SUM(CASE WHEN signal IN ('UP','DOWN') AND (settled = 0 OR settlement_source IS NULL OR settlement_source <> 'KALSHI_VERIFIED') THEN 1 ELSE 0 END) AS pending,
                          SUM(CASE WHEN settled = 1 AND settlement_source = 'KALSHI_VERIFIED'
                                   AND won = 1 THEN 1 ELSE 0 END) AS wins,
                          SUM(CASE WHEN settled = 1 AND settlement_source = 'KALSHI_VERIFIED'
                                   AND won = 0 THEN 1 ELSE 0 END) AS losses,
                          SUM(CASE WHEN settled = 1 AND settlement_source <> 'KALSHI_VERIFIED'
                                   AND signal IN ('UP','DOWN') THEN 1 ELSE 0 END) AS unverified_settled,
                          AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                              FILTER (WHERE settled = 1 AND settlement_source = 'KALSHI_VERIFIED'
                                      AND actual_outcome IN ('UP','DOWN')) AS brier_score
                   FROM checkpoint_predictions
                   WHERE checkpoint_type <> 'REVERSAL_WARNING'
                   GROUP BY checkpoint_type
                   ORDER BY CASE checkpoint_type
                       WHEN 'PRIMARY_10M' THEN 1
                       WHEN 'CONFIRM_7M' THEN 2
                       WHEN 'BACKUP_5M' THEN 3 ELSE 4 END"""
             ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                wins, losses = int(item["wins"] or 0), int(item["losses"] or 0)
                item["verified_scored"] = wins + losses
                item["accuracy_pct"] = round(wins / (wins + losses) * 100.0, 2) if wins + losses else None
                item["brier_score"] = round(float(item["brier_score"]), 4) if item["brier_score"] is not None else None
                for key in ("total", "passes", "pending", "wins", "losses", "unverified_settled"):
                    item[key] = int(item[key] or 0)
                result.append(item)
            return result

    def record_settlement_win_radar_observation(self, contract_ticker: str, epoch_ts: float,
            seconds_remaining: float, strike_price: float, brti_price: float,
            up_probability: float, down_probability: float, signal: str,
            evidence_quality: float, status: str, payload: dict) -> int:
        """Persist one deduplicated settlement-probability observation per 10s bucket."""
        if not str(contract_ticker).startswith("KXBTC15M"):
            raise ValueError("Settlement win radar requires an official BTC 15-minute contract")
        if signal not in ("UP", "DOWN", "WAIT"):
            raise ValueError("Settlement win radar signal must be UP, DOWN, or WAIT")
        values = (epoch_ts, seconds_remaining, strike_price, brti_price, up_probability, down_probability, evidence_quality)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("Settlement win radar contains a non-finite numeric value")
        if float(seconds_remaining) < 0 or float(strike_price) <= 0 or float(brti_price) <= 0:
            raise ValueError("Settlement win radar contains invalid contract or price values")
        if not (0 <= float(up_probability) <= 1 and 0 <= float(down_probability) <= 1
                and abs(float(up_probability) + float(down_probability) - 1) <= 0.002
                and 0 <= float(evidence_quality) <= 1):
            raise ValueError("Settlement win radar probabilities or quality are outside valid bounds")
        bucket = int(float(epoch_ts) // 10.0)
        encoded = json.dumps(payload, default=lambda v: getattr(v, "value", str(v)), allow_nan=False)
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO settlement_win_radar_observations (
                    contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                    strike_price, brti_price, up_probability, down_probability,
                    signal, evidence_quality, status, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (contract_ticker, observation_bucket) DO NOTHING RETURNING id""",
                (contract_ticker, bucket, float(epoch_ts), float(seconds_remaining), float(strike_price),
                 float(brti_price), float(up_probability), float(down_probability), signal,
                 float(evidence_quality), str(status), encoded))
            row = cur.fetchone()
            if row is not None:
                return int(row["id"])
            row = conn.execute(
                "SELECT id FROM settlement_win_radar_observations WHERE contract_ticker = ? AND observation_bucket = ?",
                (contract_ticker, bucket)).fetchone()
            return int(row["id"])

    def get_settlement_win_radar_history(self, limit: int = 100, contract_ticker: Optional[str] = None) -> List[dict]:
        limit = max(1, min(int(limit), 2000))
        with self._connection() as conn:
            if contract_ticker:
                rows = conn.execute("SELECT * FROM settlement_win_radar_observations WHERE contract_ticker = ? ORDER BY epoch_ts DESC LIMIT ?", (contract_ticker, limit)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM settlement_win_radar_observations ORDER BY epoch_ts DESC LIMIT ?", (limit,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json") or "{}")
            result.append(item)
        return result

    def get_settlement_win_radar_stats(
        self, contract_tickers: Optional[List[str]] = None
    ) -> dict:
        """Return radar metrics using database-side aggregation.

        Observation-level metrics remain descriptive. Contract and checkpoint
        metrics first aggregate within each contract, then weight contracts
        equally. Official Kalshi settlements and all proxy settlements (including
        NULL legacy sources) remain separate.
        """
        ticker_filter = ""
        params = ()
        if contract_tickers is not None:
            tickers = list(dict.fromkeys(str(t) for t in contract_tickers))
            if not tickers:
                ticker_filter = " AND 1=0"
            else:
                ticker_filter = " AND contract_ticker IN (" + ",".join("?" for _ in tickers) + ")"
                params = tuple(tickers)

        base = """
            FROM settlement_win_radar_observations
            WHERE settled = 1 AND actual_outcome IN ('UP','DOWN')
        """ + ticker_filter
        with self._connection() as conn:
            total = conn.execute(
                "SELECT COUNT(*) AS count FROM settlement_win_radar_observations WHERE 1=1" + ticker_filter,
                params,
            ).fetchone()

            observation_rows = conn.execute(
                """
                SELECT CASE WHEN settlement_source = 'KALSHI_VERIFIED'
                            THEN 'official_verified' ELSE 'price_proxy_separate' END AS source,
                       COUNT(*) AS settled_observations,
                       COUNT(*) FILTER (WHERE signal IN ('UP','DOWN')) AS directional_calls,
                       COUNT(direction_correct) FILTER (WHERE signal IN ('UP','DOWN')) AS graded_directional,
                       COALESCE(SUM(direction_correct) FILTER (
                           WHERE signal IN ('UP','DOWN') AND direction_correct IS NOT NULL
                       ), 0) AS directional_correct,
                       AVG(brier_score) AS brier_score,
                       COUNT(brier_score) AS brier_samples
                """ + base + " GROUP BY 1",
                params,
            ).fetchall()

            contract_rows = conn.execute(
                """
                WITH base AS (
                    SELECT CASE WHEN settlement_source = 'KALSHI_VERIFIED'
                                THEN 'official_verified' ELSE 'price_proxy_separate' END AS source,
                           contract_ticker, epoch_ts, seconds_remaining, signal,
                           brier_score, direction_correct
                    """ + base + """
                ), per_contract AS (
                    SELECT source, contract_ticker,
                           AVG(brier_score) AS contract_brier,
                           COUNT(brier_score) AS brier_samples
                    FROM base GROUP BY source, contract_ticker
                ), ranked_direction AS (
                    SELECT source, contract_ticker, direction_correct,
                           ROW_NUMBER() OVER (
                               PARTITION BY source, contract_ticker
                               ORDER BY epoch_ts DESC, seconds_remaining ASC
                           ) AS rn
                    FROM base WHERE signal IN ('UP','DOWN')
                )
                SELECT p.source, p.contract_ticker, p.contract_brier,
                       p.brier_samples, d.direction_correct AS latest_direction_correct
                FROM per_contract p
                LEFT JOIN ranked_direction d
                  ON d.source = p.source AND d.contract_ticker = p.contract_ticker AND d.rn = 1
                """,
                params,
            ).fetchall()

            checkpoint_rows = conn.execute(
                """
                WITH base AS (
                    SELECT CASE WHEN settlement_source = 'KALSHI_VERIFIED'
                                THEN 'official_verified' ELSE 'price_proxy_separate' END AS source,
                           contract_ticker, epoch_ts, seconds_remaining, signal,
                           brier_score, direction_correct
                    """ + base + """
                ), windows AS (
                    SELECT '10m' AS checkpoint, 540.0 AS low, 660.0 AS high
                    UNION ALL SELECT '5m', 240.0, 360.0
                    UNION ALL SELECT '1m', 0.0, 120.0
                ), selected AS (
                    SELECT b.source, b.contract_ticker, w.checkpoint,
                           b.epoch_ts, b.seconds_remaining, b.signal,
                           b.brier_score, b.direction_correct
                    FROM base b JOIN windows w
                      ON b.seconds_remaining BETWEEN w.low AND w.high
                ), per_contract AS (
                    SELECT source, contract_ticker, checkpoint,
                           AVG(brier_score) AS contract_brier,
                           COUNT(brier_score) AS brier_samples
                    FROM selected GROUP BY source, contract_ticker, checkpoint
                ), ranked_direction AS (
                    SELECT source, contract_ticker, checkpoint, direction_correct,
                           ROW_NUMBER() OVER (
                               PARTITION BY source, contract_ticker, checkpoint
                               ORDER BY epoch_ts DESC
                           ) AS rn
                    FROM selected WHERE signal IN ('UP','DOWN')
                )
                SELECT p.source, p.contract_ticker, p.checkpoint,
                       p.contract_brier, p.brier_samples,
                       d.direction_correct AS latest_direction_correct
                FROM per_contract p
                LEFT JOIN ranked_direction d
                  ON d.source = p.source AND d.contract_ticker = p.contract_ticker
                 AND d.checkpoint = p.checkpoint AND d.rn = 1
                """,
                params,
            ).fetchall()

        sources = {
            "official_verified": {
                "settled_observations": 0, "directional_calls": 0,
                "directional_correct": 0, "directional_incorrect": 0,
                "directional_accuracy_pct": None, "brier_score": None,
                "brier_samples": 0,
            },
            "price_proxy_separate": {
                "settled_observations": 0, "directional_calls": 0,
                "directional_correct": 0, "directional_incorrect": 0,
                "directional_accuracy_pct": None, "brier_score": None,
                "brier_samples": 0,
            },
        }
        for row in observation_rows:
            item = dict(row)
            graded = int(item["graded_directional"] or 0)
            correct = int(item["directional_correct"] or 0)
            brier = item["brier_score"]
            sources[item["source"]].update({
                "settled_observations": int(item["settled_observations"] or 0),
                "directional_calls": int(item["directional_calls"] or 0),
                "directional_correct": correct,
                "directional_incorrect": graded - correct,
                "directional_accuracy_pct": round(correct / graded * 100, 2) if graded else None,
                "brier_score": round(float(brier), 6) if brier is not None else None,
                "brier_samples": int(item["brier_samples"] or 0),
            })

        contract_groups = {"official_verified": [], "price_proxy_separate": []}
        for row in contract_rows:
            contract_groups[row["source"]].append(dict(row))

        checkpoint_groups = {
            source: {"10m": [], "5m": [], "1m": []}
            for source in sources
        }
        for row in checkpoint_rows:
            item = dict(row)
            checkpoint_groups[item["source"]][item["checkpoint"]].append(item)

        def mean_or_none(values):
            return round(sum(values) / len(values), 6) if values else None

        def contract_summary(items):
            briers = [float(r["contract_brier"]) for r in items if r["contract_brier"] is not None]
            directional = [
                int(r["latest_direction_correct"]) for r in items
                if r["latest_direction_correct"] is not None
            ]
            settled_contracts = len(items)
            return {
                "settled_contracts": settled_contracts,
                "contracts_with_brier": len(briers),
                "contract_mean_brier_score": mean_or_none(briers),
                "contracts_with_directional_call": len(directional),
                "latest_directional_correct": sum(directional),
                "latest_directional_incorrect": len(directional) - sum(directional),
                "latest_directional_accuracy_pct": (
                    round(sum(directional) / len(directional) * 100, 2) if directional else None
                ),
                "calibration_eligible": len(briers) >= 30,
                "calibration_status": (
                    "SAMPLE_THRESHOLD_MET_NOT_FITTED"
                    if len(briers) >= 30 else "INSUFFICIENT_INDEPENDENT_CONTRACTS"
                ),
            }

        def checkpoint_summary(items):
            briers = [float(r["contract_brier"]) for r in items if r["contract_brier"] is not None]
            directional = [
                int(r["latest_direction_correct"]) for r in items
                if r["latest_direction_correct"] is not None
            ]
            return {
                "contracts_with_brier": len(briers),
                "contract_mean_brier_score": mean_or_none(briers),
                "contracts_with_directional_call": len(directional),
                "latest_directional_accuracy_pct": (
                    round(sum(directional) / len(directional) * 100, 2) if directional else None
                ),
            }

        for source, metrics in sources.items():
            metrics["observation_level"] = dict(metrics)
            metrics["contract_level"] = contract_summary(contract_groups[source])
            metrics["checkpoint_contract_level"] = {
                checkpoint: checkpoint_summary(checkpoint_groups[source][checkpoint])
                for checkpoint in ("10m", "5m", "1m")
            }

        return {
            "observations_total": int(total["count"] or 0),
            "metric_policy": {
                "observation_level": "Repeated samples; descriptive only, not independent contract count.",
                "contract_level": "One equal-weight contribution per settled contract; Brier averages that contract's observations and direction uses its latest directional call.",
                "checkpoint_windows_seconds_remaining": {
                    "10m": [540, 660], "5m": [240, 360], "1m": [0, 120]
                },
                "calibration_minimum_independent_contracts": 30,
                "calibration_is_fitted": False,
            },
            "official_verified": sources["official_verified"],
            "price_proxy_separate": sources["price_proxy_separate"],
        }

    def record_absorption_reversal_observation(
        self,
        contract_ticker: str,
        epoch_ts: float,
        seconds_remaining: float,
        strike_price: float,
        classification: str,
        signal: str,
        strength: float,
        confidence: float,
        reversal_confirmed: bool,
        payload: dict,
    ) -> int:
        """Persist an event-level research observation; never an execution lock."""
        if not str(contract_ticker).startswith("KXBTC15M"):
            raise ValueError("Absorption/reversal observations require an official BTC 15-minute contract")
        if signal not in ("UP", "DOWN"):
            raise ValueError("Only directional absorption hypotheses can be recorded")
        numeric = (epoch_ts, seconds_remaining, strike_price, strength, confidence)
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("Absorption/reversal observation contains a non-finite numeric value")
        if not 0.0 <= float(strength) <= 100.0 or not 0.0 <= float(confidence) <= 100.0:
            raise ValueError("Absorption/reversal strength and confidence must be between 0 and 100")
        observation_bucket = int(float(epoch_ts) // 10.0)
        encoded = json.dumps(
            payload,
            default=lambda value: getattr(value, "value", str(value)),
            allow_nan=False,
        )
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO absorption_reversal_observations (
                    contract_ticker, observation_bucket, epoch_ts, seconds_remaining,
                    strike_price, classification, signal, strength, confidence,
                    reversal_confirmed, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (contract_ticker, observation_bucket) DO NOTHING
                RETURNING id""",
                (
                    contract_ticker, observation_bucket, float(epoch_ts),
                    float(seconds_remaining), float(strike_price), str(classification),
                    signal, float(strength), float(confidence), int(bool(reversal_confirmed)),
                    encoded,
                ),
            )
            row = cur.fetchone()
            if row is not None:
                return int(row["id"])
            existing = conn.execute(
                """SELECT id FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND observation_bucket = ?""",
                (contract_ticker, observation_bucket),
            ).fetchone()
            return int(existing["id"])

    def get_absorption_reversal_history(
        self, limit: int = 100, contract_ticker: Optional[str] = None
    ) -> List[dict]:
        limit = max(1, min(int(limit), 2000))
        with self._connection() as conn:
            if contract_ticker:
                rows = conn.execute(
                    """SELECT * FROM absorption_reversal_observations
                       WHERE contract_ticker = ? ORDER BY epoch_ts DESC LIMIT ?""",
                    (contract_ticker, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM absorption_reversal_observations
                       ORDER BY epoch_ts DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json") or "{}")
            result.append(item)
        return result

    def get_absorption_reversal_stats(self) -> dict:
        """Aggregate settled absorption outcomes in PostgreSQL without loading history."""
        with self._connection() as conn:
            row = conn.execute(
                """SELECT
                       COUNT(*) AS observations_total,
                       COUNT(*) FILTER (
                           WHERE settled = 1 AND direction_correct IS NOT NULL
                             AND settlement_source = 'KALSHI_VERIFIED'
                       ) AS directional_scored,
                       COALESCE(SUM(direction_correct) FILTER (
                           WHERE settled = 1 AND direction_correct IS NOT NULL
                             AND settlement_source = 'KALSHI_VERIFIED'
                       ), 0) AS directional_correct,
                       COUNT(*) FILTER (
                           WHERE settled = 1 AND direction_correct IS NOT NULL
                             AND settlement_source = 'KALSHI_VERIFIED'
                             AND reversal_confirmed = 1
                       ) AS confirmed_reversals_scored,
                       COALESCE(SUM(direction_correct) FILTER (
                           WHERE settled = 1 AND direction_correct IS NOT NULL
                             AND settlement_source = 'KALSHI_VERIFIED'
                             AND reversal_confirmed = 1
                       ), 0) AS confirmed_reversals_correct,
                       COUNT(*) FILTER (
                           WHERE settled = 1 AND direction_correct IS NOT NULL
                             AND settlement_source IS DISTINCT FROM 'KALSHI_VERIFIED'
                       ) AS price_proxy_scored,
                       COALESCE(SUM(direction_correct) FILTER (
                           WHERE settled = 1 AND direction_correct IS NOT NULL
                             AND settlement_source IS DISTINCT FROM 'KALSHI_VERIFIED'
                       ), 0) AS price_proxy_correct
                   FROM absorption_reversal_observations"""
            ).fetchone()

        directional = int(row["directional_scored"] or 0)
        correct = int(row["directional_correct"] or 0)
        confirmed = int(row["confirmed_reversals_scored"] or 0)
        confirmed_correct = int(row["confirmed_reversals_correct"] or 0)
        proxy = int(row["price_proxy_scored"] or 0)
        proxy_correct = int(row["price_proxy_correct"] or 0)
        return {
            "observations_total": int(row["observations_total"] or 0),
            "directional_scored": directional,
            "directional_correct": correct,
            "directional_incorrect": directional - correct,
            "directional_accuracy_pct": round(correct / directional * 100.0, 2) if directional else None,
            "confirmed_reversals_scored": confirmed,
            "confirmed_reversals_correct": confirmed_correct,
            "confirmed_reversals_incorrect": confirmed - confirmed_correct,
            "confirmed_reversal_accuracy_pct": round(confirmed_correct / confirmed * 100.0, 2) if confirmed else None,
            "price_proxy_scored": proxy,
            "price_proxy_correct": proxy_correct,
            "price_proxy_incorrect": proxy - proxy_correct,
            "price_proxy_accuracy_pct": round(proxy_correct / proxy * 100.0, 2) if proxy else None,
        }

    def record_trade(self, tr: TradeRecord) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO trades (
                    mode, contract_ticker, timestamp_iso, side, contracts,
                    entry_price, quote_source, fee_paid, fair_prob_at_entry,
                    net_edge, status, pnl_usd, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (tr.mode, tr.contract_ticker, tr.timestamp_iso, tr.side, tr.contracts,
                 tr.entry_price, tr.quote_source, tr.fee_paid, tr.fair_prob_at_entry,
                 tr.net_edge, tr.status, tr.pnl_usd, tr.notes),
            )
            return int(cur.lastrowid)

    def get_unsettled_contract_tickers(self) -> List[str]:
        # Only canonical official Kalshi BTC 15-minute tickers may reach the
        # settlement API. Test fixtures and malformed lookalikes stay out.
        with self._connection() as conn:
            rows = conn.execute(
                """WITH pending AS (
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM predictions
                       WHERE settled = 0 AND is_official_lock = 1
                         AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT o.contract_ticker, MIN(o.epoch_ts) AS first_seen
                       FROM prediction_observations o
                       WHERE o.contract_ticker LIKE 'KXBTC15M%'
                         AND o.contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                         AND NOT EXISTS (
                             SELECT 1 FROM predictions p
                             WHERE p.contract_ticker = o.contract_ticker
                               AND p.is_official_lock = 1 AND p.settled = 1
                         )
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = o.contract_ticker
                         )
                       GROUP BY o.contract_ticker
                       UNION ALL
                       SELECT contract_ticker,
                              COALESCE(EXTRACT(EPOCH FROM MIN(timestamp_iso::timestamptz)), 0.0) AS first_seen
                       FROM trades
                       WHERE status = 'OPEN' AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM settlement_win_radar_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                         AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}$'
                       GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM early_engine_checkpoints
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM forecast_locks
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM checkpoint_predictions
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                       UNION ALL
                       SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                       FROM absorption_reversal_observations
                       WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%'
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                       GROUP BY contract_ticker
                        UNION ALL
                        SELECT contract_ticker, MIN(epoch_ts) AS first_seen
                        FROM settlement_win_radar_observations
                        WHERE settled = 0 AND contract_ticker LIKE 'KXBTC15M%' AND contract_ticker ~ '^KXBTC15M-[0-9]{2}[A-Z]{3}[0-9]{6}-[0-9]{2}
                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result

                        GROUP BY contract_ticker
                   )
                   SELECT contract_ticker, MIN(first_seen) AS first_seen
                   FROM pending
                   GROUP BY contract_ticker
                   ORDER BY first_seen ASC"""
            ).fetchall()
            return [row["contract_ticker"] for row in rows]

    def count_trades_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM trades WHERE contract_ticker = ?", (contract_ticker,)).fetchone()
            return int(row["c"])

    def count_open_contracts_for_ticker(self, contract_ticker: str) -> int:
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(contracts), 0) AS c FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchone()
            return int(row["c"])

    def settle_contract(self, contract_ticker: str, settlement_price: Optional[float], official_result: Optional[str] = None, settlement_source: str = "SPOT_CLOSE_PROXY") -> int:
        # A verified outcome may be authoritative even when Kalshi omits
        # expiration_value. Never substitute the current BTC price from a later
        # contract; retain NULL for an unavailable settlement price.
        if official_result not in ("UP", "DOWN"):
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                return 0
            if not math.isfinite(settlement_price) or settlement_price <= 0:
                return 0
        elif settlement_price is not None:
            try:
                settlement_price = float(settlement_price)
            except (TypeError, ValueError, OverflowError):
                settlement_price = None
            if settlement_price is not None and (not math.isfinite(settlement_price) or settlement_price <= 0):
                settlement_price = None
        with self._connection(immediate=True) as conn:
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                conn.execute(
                    """INSERT INTO verified_contract_settlements
                       (contract_ticker, actual_outcome, settlement_price, settlement_source, settled_at_epoch)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (contract_ticker) DO NOTHING""",
                    (contract_ticker, official_result, settlement_price, settlement_source, time.time()),
                )
            rows = conn.execute("SELECT * FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 AND settled = 0", (contract_ticker,)).fetchall()
            updated = 0
            for r in rows:
                strike = float(r["strike_price"])
                outcome = official_result if official_result in ("UP", "DOWN") else ("UP" if settlement_price >= strike else "DOWN")
                def grade(sig: str) -> Optional[int]:
                    return None if sig == "WAIT" else (1 if sig == outcome else 0)
                conn.execute(
                    """UPDATE predictions SET settled = 1, settlement_source = ?, settlement_price = ?,
                       actual_outcome = ?, final_won = ?, main_won = ?, early_won = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, grade(r["final_signal"]), grade(r["main_signal"]), grade(r["early_signal"]), r["id"]),
                )
                updated += 1

            absorption_rows = conn.execute(
                """SELECT id, signal, strike_price FROM absorption_reversal_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in absorption_rows:
                observation_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(observation["strike_price"]) else "DOWN"
                )
                direction_correct = int(observation["signal"] == observation_outcome)
                conn.execute(
                    """UPDATE absorption_reversal_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, observation_outcome, direction_correct, observation["id"]),
                )

            win_radar_rows = conn.execute(
                """SELECT id, signal, up_probability, strike_price FROM settlement_win_radar_observations
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for observation in win_radar_rows:
                actual_up = 1.0 if official_result == "UP" else 0.0 if official_result == "DOWN" else (
                    1.0 if settlement_price >= float(observation["strike_price"]) else 0.0
                )
                actual_outcome_for_radar = "UP" if actual_up == 1.0 else "DOWN"
                direction_correct = (
                    None if observation["signal"] == "WAIT"
                    else int(observation["signal"] == actual_outcome_for_radar)
                )
                brier = (float(observation["up_probability"]) - actual_up) ** 2
                conn.execute(
                    """UPDATE settlement_win_radar_observations SET settled = 1,
                       settlement_source = ?, actual_outcome = ?, direction_correct = ?,
                       brier_score = ? WHERE id = ? AND settled = 0""",
                    (settlement_source, actual_outcome_for_radar, direction_correct,
                     brier, observation["id"]),
                )

            # Persist proxy settlement metadata for reconciliation; official
            # accuracy remains restricted to KALSHI_VERIFIED in the scoreboard.
            checkpoint_rows = conn.execute(
                """SELECT id, signal, strike_price FROM checkpoint_predictions
                   WHERE contract_ticker = ? AND settled = 0""",
                (contract_ticker,),
            ).fetchall()
            for checkpoint in checkpoint_rows:
                checkpoint_outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(checkpoint["strike_price"]) else "DOWN"
                )
                checkpoint_won = (
                    None if checkpoint["signal"] == "WAIT"
                    else int(checkpoint["signal"] == checkpoint_outcome)
                )
                conn.execute(
                    """UPDATE checkpoint_predictions SET settled = 1,
                       settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE id = ? AND settled = 0""",
                    (settlement_source, settlement_price, checkpoint_outcome,
                     checkpoint_won, checkpoint["id"]),
                )

            # Replace proxy grade with the verified Kalshi outcome once available.
            # Only settlement metadata changes; checkpoint forecast fields stay immutable.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                proxy_rows = conn.execute(
                    """SELECT id, signal FROM checkpoint_predictions
                       WHERE contract_ticker = ? AND settled = 1
                         AND settlement_source <> 'KALSHI_VERIFIED'""",
                    (contract_ticker,),
                ).fetchall()
                for checkpoint in proxy_rows:
                    checkpoint_won = (
                        None if checkpoint["signal"] == "WAIT"
                        else int(checkpoint["signal"] == official_result)
                    )
                    conn.execute(
                        """UPDATE checkpoint_predictions SET settlement_source = ?,
                           settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 1
                             AND settlement_source <> 'KALSHI_VERIFIED'""",
                        (settlement_source, settlement_price, official_result,
                         checkpoint_won, checkpoint["id"]),
                    )

            forecast_locks = conn.execute(
                "SELECT * FROM forecast_locks WHERE contract_ticker = ? AND settled = 0",
                (contract_ticker,),
            ).fetchall()
            for lock in forecast_locks:
                outcome = official_result if official_result in ("UP", "DOWN") else (
                    "UP" if settlement_price >= float(lock["strike_price"]) else "DOWN"
                )
                won = int(lock["signal"] == outcome)
                conn.execute(
                    """UPDATE forecast_locks SET settled = 1, settlement_source = ?,
                       settlement_price = ?, actual_outcome = ?, won = ?
                       WHERE contract_ticker = ? AND settled = 0""",
                    (settlement_source, settlement_price, outcome, won, contract_ticker),
                )

            # Only a verified Kalshi result may grade this independent checkpoint.
            if settlement_source == "KALSHI_VERIFIED" and official_result in ("UP", "DOWN"):
                early_rows = conn.execute(
                    "SELECT id, signal FROM early_engine_checkpoints WHERE contract_ticker = ? AND settled = 0",
                    (contract_ticker,),
                ).fetchall()
                for early_row in early_rows:
                    early_won = None if early_row["signal"] == "WAIT" else int(early_row["signal"] == official_result)
                    conn.execute(
                        """UPDATE early_engine_checkpoints SET settled = 1,
                           settlement_source = ?, settlement_price = ?, actual_outcome = ?, won = ?
                           WHERE id = ? AND settled = 0""",
                        (settlement_source, settlement_price, official_result, early_won, early_row["id"]),
                    )
                    updated += 1

            open_trades = conn.execute("SELECT * FROM trades WHERE contract_ticker = ? AND status = 'OPEN'", (contract_ticker,)).fetchall()
            for tr in open_trades:
                pred_row = conn.execute("SELECT strike_price, actual_outcome FROM predictions WHERE contract_ticker = ? AND is_official_lock = 1 LIMIT 1", (contract_ticker,)).fetchone()
                if pred_row and pred_row["actual_outcome"] in ("UP", "DOWN"):
                    yes_won = pred_row["actual_outcome"] == "UP"
                elif official_result in ("UP", "DOWN"):
                    yes_won = official_result == "UP"
                elif pred_row is not None and settlement_price is not None:
                    # A price-only proxy can grade a trade only when this
                    # contract's own official prediction row supplies its strike.
                    # Never treat the settlement price itself as the strike.
                    yes_won = float(settlement_price) >= float(pred_row["strike_price"])
                else:
                    # Without an official outcome or this contract's strike,
                    # the trade remains OPEN for a later verified reconciliation.
                    continue
                won = (tr["side"] == "YES" and yes_won) or (tr["side"] == "NO" and not yes_won)
                payout = float(tr["contracts"]) * 1.0 if won else 0.0
                cost = (float(tr["contracts"]) * float(tr["entry_price"])) + float(tr["fee_paid"])
                settled_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                conn.execute("UPDATE trades SET status = 'SETTLED', pnl_usd = ?, settled_at = ? WHERE id = ?", (round(payout - cost, 4), settled_at, tr["id"]))
            return updated

    def get_today_realized_pnl(self) -> float:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connection() as conn:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS p FROM trades WHERE status = 'SETTLED' AND settled_at LIKE ?", (f"{today_prefix}%",)).fetchone()
            return float(row["p"])

    def get_recent_predictions(self, limit: int = 25) -> List[PredictionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE is_official_lock = 1 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                PredictionRecord(
                    id=r["id"], is_official_lock=bool(r["is_official_lock"]), contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    epoch_ts=r["epoch_ts"], strike_price=r["strike_price"], btc_price_at_pred=r["btc_price_at_pred"],
                    seconds_remaining=r["seconds_remaining"], main_signal=Signal(r["main_signal"]),
                    early_signal=Signal(r["early_signal"]), final_signal=Signal(r["final_signal"]),
                    confidence=r["confidence"], up_prob=r["up_prob"], down_prob=r["down_prob"],
                    regime=_parse_market_regime(r["regime"]), brti_cohort=r["brti_cohort"],
                    brti_side_at_lock=r["brti_side_at_lock"], spot_side_at_lock=r["spot_side_at_lock"],
                    settled=bool(r["settled"]), settlement_source=r["settlement_source"],
                    settlement_price=r["settlement_price"], actual_outcome=r["actual_outcome"],
                    final_won=None if r["final_won"] is None else bool(r["final_won"]),
                    main_won=None if r["main_won"] is None else bool(r["main_won"]),
                    early_won=None if r["early_won"] is None else bool(r["early_won"]),
                ) for r in rows
            ]

    def get_recent_trades(self, limit: int = 20) -> List[TradeRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [
                TradeRecord(
                    id=r["id"], mode=r["mode"], contract_ticker=r["contract_ticker"], timestamp_iso=r["timestamp_iso"],
                    side=r["side"], contracts=r["contracts"], entry_price=r["entry_price"], quote_source=r["quote_source"],
                    fee_paid=r["fee_paid"], fair_prob_at_entry=r["fair_prob_at_entry"], net_edge=r["net_edge"],
                    status=r["status"], pnl_usd=r["pnl_usd"], notes=r["notes"],
                ) for r in rows
            ]

    def get_scoreboard(self) -> Scoreboard:
        """Build scoreboard metrics with bounded PostgreSQL aggregates."""
        with self._connection() as conn:
            p = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE settled = 0) AS pending,
                       COUNT(*) FILTER (WHERE final_signal = 'WAIT') AS waits,
                       COUNT(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS final_n,
                       COALESCE(SUM(final_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND final_won IS NOT NULL), 0) AS final_wins,
                       COUNT(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS main_n,
                       COALESCE(SUM(main_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND main_won IS NOT NULL), 0) AS main_wins,
                       COUNT(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1) AS early_n,
                       COALESCE(SUM(early_won) FILTER (WHERE settled = 1 AND is_official_lock = 1 AND early_won IS NOT NULL), 0) AS early_wins,
                       AVG(POWER(up_prob - CASE WHEN actual_outcome = 'UP' THEN 1.0 ELSE 0.0 END, 2))
                           FILTER (WHERE settled = 1 AND is_official_lock = 1 AND actual_outcome IN ('UP','DOWN')) AS brier
                   FROM predictions WHERE is_official_lock = 1"""
            ).fetchone()
            f = conn.execute(
                """SELECT
                       COUNT(*) AS n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI') AS brti_n,
                       COUNT(*) FILTER (WHERE forecast_mode = 'TAPE_ONLY') AS tape_n,
                       COALESCE(SUM(won), 0) AS wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'OFFICIAL_BRTI'), 0) AS brti_wins,
                       COALESCE(SUM(won) FILTER (WHERE forecast_mode = 'TAPE_ONLY'), 0) AS tape_wins,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                       ) AS market_n,
                       COUNT(*) FILTER (
                           WHERE kalshi_yes_probability IS NOT NULL
                             AND actual_outcome IN ('UP','DOWN')
                             AND ABS(kalshi_yes_probability - 0.5) >= 0.05
                             AND ((kalshi_yes_probability > 0.5) = (actual_outcome = 'UP'))
                       ) AS market_wins
                   FROM forecast_locks WHERE settled = 1 AND won IS NOT NULL"""
            ).fetchone()
            early_stats = conn.execute(
                """SELECT COUNT(*) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL) AS n,
                          COALESCE(SUM(won) FILTER (WHERE signal IN ('UP','DOWN') AND won IS NOT NULL), 0) AS wins
                   FROM early_engine_checkpoints WHERE settled = 1"""
            ).fetchone()
            trade_stats = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(pnl_usd), 0.0) AS pnl FROM trades WHERE status != 'REJECTED'"
            ).fetchone()

        def metrics(n, wins):
            n, wins = int(n or 0), int(wins or 0)
            return n, wins, n - wins, round(wins / n * 100.0, 2) if n else 0.0

        f_n, f_wins, f_losses, f_acc = metrics(p["final_n"], p["final_wins"])
        m_n, m_wins, m_losses, m_acc = metrics(p["main_n"], p["main_wins"])
        e_n, e_wins, e_losses, e_acc = metrics(p["early_n"], p["early_wins"])
        ec_n, ec_wins, ec_losses, ec_acc = metrics(early_stats["n"], early_stats["wins"])
        ff_n, ff_wins, ff_losses, ff_acc = metrics(f["n"], f["wins"])
        fb_n, fb_wins, fb_losses, fb_acc = metrics(f["brti_n"], f["brti_wins"])
        ft_n, ft_wins, ft_losses, ft_acc = metrics(f["tape_n"], f["tape_wins"])
        market_n, market_wins, market_losses, market_acc = metrics(f["market_n"], f["market_wins"])
        realized_pnl = round(float(trade_stats["pnl"] or 0.0), 2)
        today_pnl = self.get_today_realized_pnl()
        return Scoreboard(
            total_predictions=int(p["total"] or 0), pending_predictions=int(p["pending"] or 0),
            total_settled=f_n, final_scored=f_n, final_wins=f_wins, final_losses=f_losses,
            final_accuracy_pct=f_acc, main_scored=m_n, main_wins=m_wins, main_losses=m_losses,
            main_accuracy_pct=m_acc, early_scored=e_n, early_wins=e_wins, early_losses=e_losses,
            early_accuracy_pct=e_acc,
            early_checkpoint_scored=ec_n, early_checkpoint_wins=ec_wins,
            early_checkpoint_losses=ec_losses, early_checkpoint_accuracy_pct=ec_acc,
            forecast_scored=ff_n, forecast_wins=ff_wins, forecast_losses=ff_losses,
            forecast_accuracy_pct=ff_acc,
            forecast_brti_scored=fb_n, forecast_brti_wins=fb_wins,
            forecast_brti_losses=fb_losses, forecast_brti_accuracy_pct=fb_acc,
            forecast_tape_scored=ft_n, forecast_tape_wins=ft_wins,
            forecast_tape_losses=ft_losses, forecast_tape_accuracy_pct=ft_acc,
            kalshi_market_scored=market_n, kalshi_market_wins=market_wins,
            kalshi_market_losses=market_losses, kalshi_market_accuracy_pct=market_acc,
            brier_score=round(float(p["brier"]), 4) if p["brier"] is not None else None,
            waits_issued=int(p["waits"] or 0), trading_mode=settings.trading_mode,
            bankroll_usd=round(settings.paper_bankroll_usd + realized_pnl, 2),
            realized_pnl_usd=realized_pnl, total_trades=int(trade_stats["cnt"] or 0),
            daily_loss_locked=(today_pnl <= -abs(settings.max_daily_loss_usd)),
        )


    def get_forecast_calibration(self) -> Dict[str, float]:
        """Calibrate Engine F only from its own settled, immutable forecast locks.

        F uses an identity calibrator until at least 30 settled official-BRTI
        research locks exist. Tape-only research locks are scored separately
        and never contaminate the official-BRTI probability calibrator.
        """
        now = time.monotonic()
        if (
            self._forecast_calibration_cache is not None
            and now - self._forecast_calibration_cache_ts < 30.0
        ):
            return dict(self._forecast_calibration_cache)

        calibration = {
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM forecast_locks
                   WHERE settled = 1 AND actual_outcome IN ('UP', 'DOWN')
                     AND won IS NOT NULL AND forecast_mode = 'OFFICIAL_BRTI'
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()

        if len(rows) < 30:
            self._forecast_calibration_cache = dict(calibration)
            self._forecast_calibration_cache_ts = now
            return calibration

        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([
            1.0 if row["actual_outcome"] == "UP" else 0.0
            for row in rows
        ], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break

        calibration["calibration_intercept"] = round(
            float(np.clip(beta[0], -1.0, 1.0)), 4
        )
        calibration["calibration_slope"] = round(
            float(np.clip(beta[1], 0.25, 2.5)), 4
        )
        calibration["calibration_samples"] = len(rows)
        self._forecast_calibration_cache = dict(calibration)
        self._forecast_calibration_cache_ts = now
        return calibration

    def get_engine_weights(self) -> Dict[str, float]:
        """Return cached engine weights and a settled-outcome probability calibrator.

        Calibration is refreshed every 30 seconds rather than on every one-second
        prediction cycle, keeping database reads and fitting work bounded.
        """
        now = time.monotonic()
        if self._engine_weights_cache is not None and now - self._engine_weights_cache_ts < 30.0:
            return dict(self._engine_weights_cache)

        sb = self.get_scoreboard()
        weights = {
            "evidence": 1.0,
            "early": 1.0,
            "calibration_slope": 1.0,
            "calibration_intercept": 0.0,
            "calibration_samples": 0,
        }
        if sb.total_settled >= 15:
            weights["evidence"] = round(max(0.6, min(1.4, sb.main_accuracy_pct / 52.0)), 3)
            weights["early"] = round(max(0.6, min(1.4, sb.early_accuracy_pct / 52.0)), 3)

        with self._connection() as conn:
            rows = conn.execute(
                """SELECT up_prob, actual_outcome FROM predictions
                   WHERE settled = 1 AND is_official_lock = 1
                     AND final_signal IN ('UP', 'DOWN')
                     AND actual_outcome IN ('UP', 'DOWN')
                   ORDER BY epoch_ts DESC LIMIT 500"""
            ).fetchall()
        if len(rows) < 30:
            self._engine_weights_cache = dict(weights)
            self._engine_weights_cache_ts = now
            return weights

        # Fit a regularized two-parameter logistic calibration:
        # calibrated_logit = intercept + slope * logit(model_probability).
        # The prior (slope=1, intercept=0) prevents small samples from
        # producing extreme corrections.
        x = np.array([
            math.log(
                min(0.98, max(0.02, float(row["up_prob"]))) /
                (1.0 - min(0.98, max(0.02, float(row["up_prob"]))))
            )
            for row in rows
        ], dtype=float)
        y = np.array([1.0 if row["actual_outcome"] == "UP" else 0.0 for row in rows], dtype=float)
        beta = np.array([0.0, 1.0], dtype=float)  # intercept, slope
        ridge = 5.0
        for _ in range(40):
            z = np.clip(beta[0] + beta[1] * x, -12.0, 12.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            variance = np.maximum(pred * (1.0 - pred), 1e-6)
            design = np.column_stack((np.ones_like(x), x))
            gradient = design.T @ (pred - y) + ridge * np.array([beta[0], beta[1] - 1.0])
            hessian = (design.T * variance) @ design + ridge * np.eye(2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            beta -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        weights["calibration_intercept"] = round(float(np.clip(beta[0], -1.0, 1.0)), 4)
        weights["calibration_slope"] = round(float(np.clip(beta[1], 0.25, 2.5)), 4)
        weights["calibration_samples"] = len(rows)
        self._engine_weights_cache = dict(weights)
        self._engine_weights_cache_ts = now
        return weights


    def get_engine_observation_backtest_rows(self) -> List[dict]:
        """Load only observations attached to verified, settled official contracts."""
        with self._connection() as conn:
            rows = conn.execute(
                """WITH verified_settlements AS (
                       SELECT contract_ticker, actual_outcome, settlement_source,
                              settled_at_epoch, NULL AS locked_strike_price
                       FROM verified_contract_settlements
                       WHERE settlement_source = 'KALSHI_VERIFIED'
                         AND actual_outcome IN ('UP', 'DOWN')
                       UNION ALL
                       SELECT p.contract_ticker, p.actual_outcome, p.settlement_source,
                              p.epoch_ts AS settled_at_epoch,
                              p.strike_price AS locked_strike_price
                       FROM predictions p
                       WHERE p.is_official_lock = 1
                         AND p.settled = 1
                         AND p.settlement_source = 'KALSHI_VERIFIED'
                         AND p.actual_outcome IN ('UP', 'DOWN')
                         AND NOT EXISTS (
                             SELECT 1 FROM verified_contract_settlements s
                             WHERE s.contract_ticker = p.contract_ticker
                         )
                   )
                   SELECT o.contract_ticker, o.epoch_ts, o.seconds_remaining,
                          o.payload_json, s.actual_outcome, s.settlement_source,
                          1 AS settled, s.locked_strike_price
                   FROM prediction_observations o
                   INNER JOIN verified_settlements s
                     ON s.contract_ticker = o.contract_ticker
                   ORDER BY s.settled_at_epoch ASC, o.epoch_ts ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            raw_payload = item.pop("payload_json") or "{}"
            try:
                item["payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                # Keep malformed historical rows visible to the evaluator as
                # rejected observations instead of failing the whole endpoint.
                item["payload"] = None
            result.append(item)
        return result

    def get_settlement_win_radar_backtest_rows(self) -> List[dict]:
        """Return compact settled snapshots for offline evaluation; no live data."""
        with self._connection() as conn:
            rows = conn.execute(
                """SELECT contract_ticker, epoch_ts, seconds_remaining, strike_price,
                          brti_price, up_probability, down_probability, signal, status,
                          settled, settlement_source, actual_outcome, payload_json
                   FROM settlement_win_radar_observations
                   WHERE settled = 1
                   ORDER BY epoch_ts ASC, contract_ticker ASC"""
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = _decode_payload_json(item.pop("payload_json"))
            result.append(item)
        return result
