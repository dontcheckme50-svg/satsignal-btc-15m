import asyncio, logging, time
from contextlib import asynccontextmanager
from typing import Optional, Set
import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from app.config import settings, storage_mount_status, persistent_storage_required
from app.database import PredictionLedger
from app.feeds import MarketDataHub, iso_now
from app.models import DashboardSnapshot
from app.orchestrator import PredictorOrchestrator
from app.win_radar_backtest import evaluate_settlement_win_radar, evaluate_settlement_win_radar_shadow
from app.engine_observation_backtest import evaluate_engine_observations
from app.early_direction_persistence_backtest import evaluate_early_direction_persistence
from app.brti_reversal_gate_backtest import evaluate_brti_reversal_gate
from app.checkpoint_comparison_backtest import evaluate_checkpoint_comparison

hub = MarketDataHub()
ledger = PredictionLedger()
orchestrator = PredictorOrchestrator(hub, ledger)
active_clients: Set[WebSocket] = set()
pending_ws_payloads: dict[WebSocket, str] = {}
ws_send_tasks: dict[WebSocket, asyncio.Task] = {}
START_TIME = time.time()
logger = logging.getLogger(__name__)

# Process-local diagnostics for the read-only BRTI research replay.
# This state is separate from prediction decisions and persistent market data.
_BRTI_BACKTEST_DIAGNOSTICS: dict = {
    "status": "idle",
    "stage": "not_started",
    "run_id": None,
    "started_at": None,
    "updated_at": None,
    "finished_at": None,
    "rows_loaded": None,
    "load_seconds": None,
    "evaluation_seconds": None,
    "total_seconds": None,
    "eligible_contracts": None,
    "holdout_contracts": None,
    "error_type": None,
    "error_message": None,
}


def _update_brti_backtest_diagnostics(**updates) -> None:
    _BRTI_BACKTEST_DIAGNOSTICS.update(updates)
    _BRTI_BACKTEST_DIAGNOSTICS["updated_at"] = iso_now()




def broadcast_snapshot(snap: DashboardSnapshot) -> None:
    if not active_clients:
        return
    payload = snap.model_dump_json()
    for ws in list(active_clients):
        pending_ws_payloads[ws] = payload
        task = ws_send_tasks.get(ws)
        if task is None or task.done():
            ws_send_tasks[ws] = asyncio.create_task(_drain_ws(ws))

async def _drain_ws(ws: WebSocket) -> None:
    try:
        while ws in active_clients:
            payload = pending_ws_payloads.pop(ws, None)
            if payload is None:
                break
            await ws.send_text(payload)
    except Exception:
        active_clients.discard(ws)
        pending_ws_payloads.pop(ws, None)
    finally:
        ws_send_tasks.pop(ws, None)
        if ws in active_clients and ws in pending_ws_payloads:
            ws_send_tasks[ws] = asyncio.create_task(_drain_ws(ws))

async def _register_websocket(ws: WebSocket) -> None:
    # Complete the initial send before registering for broadcasts. This keeps
    # the initial frame from racing the per-client sender task.
    initial = orchestrator.latest_snapshot
    initial_payload = initial.model_dump_json() if initial is not None else None
    if initial_payload is not None:
        await ws.send_text(initial_payload)

    active_clients.add(ws)
    latest = orchestrator.latest_snapshot
    if latest is not None:
        latest_payload = latest.model_dump_json()
        if latest_payload != initial_payload:
            pending_ws_payloads[ws] = latest_payload
            ws_send_tasks[ws] = asyncio.create_task(_drain_ws(ws))

@asynccontextmanager
async def lifespan(app: FastAPI):
    orchestrator.register_listener(broadcast_snapshot)
    await hub.start()
    orch_task = asyncio.create_task(orchestrator.run())
    yield
    orchestrator.stop()
    orch_task.cancel()
    await asyncio.gather(orch_task, return_exceptions=True)
    await orchestrator.shutdown_background_tasks()
    await hub.stop()

app = FastAPI(title="SATSIGNAL BTC 15M API", version="2.0.0", lifespan=lifespan)

@app.get("/api/time")
async def get_server_time():
    # Millisecond epoch is used for dashboard synchronization; the ISO display
    # timestamp is intentionally not used because it is formatted to whole seconds.
    return {"server_time_epoch_ms": time.time_ns() // 1_000_000}


@app.get("/api/health")
async def get_health():
    # Keep the process liveness response HTTP 200 so a transient storage
    # diagnostic does not trigger an unnecessary host restart. Storage health
    # is reported independently and in detail for operators.
    storage = await asyncio.to_thread(ledger.get_storage_health)
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "server_time_iso": iso_now(),
        "trading_mode": settings.trading_mode,
        "has_live_snapshot": orchestrator.latest_snapshot is not None,
        "storage_status": storage.get("status", "UNKNOWN"),
        "storage_integrity_check": storage.get("integrity_check", "UNKNOWN"),
        "storage": storage,
        "persistent_storage": storage_mount_status,
        "persistent_storage_required": persistent_storage_required,
    }


@app.get("/api/storage/health")
async def get_storage_health():
    storage = await asyncio.to_thread(ledger.get_storage_health)
    return {
        **storage,
        "persistent_storage": storage_mount_status,
        "persistent_storage_required": persistent_storage_required,
    }

@app.get("/api/orchestrator/health")
async def get_orchestrator_health():
    return orchestrator.get_runtime_health()

@app.get("/api/state")
async def get_state():
    if orchestrator.latest_snapshot is None:
        scoreboard = await asyncio.to_thread(ledger.get_scoreboard)
        return {"status": "warming_up", "server_time_iso": iso_now(), "feeds": [f.model_dump() for f in hub.get_feed_statuses()], "scoreboard": scoreboard.model_dump()}
    return orchestrator.latest_snapshot.model_dump()

@app.get("/api/prediction")
async def get_prediction():
    if orchestrator.latest_snapshot is None: return {"status": "warming_up", "signal": "WAIT", "confidence": 0.0}
    s = orchestrator.latest_snapshot
    return {"contract_ticker": s.contract.ticker, "seconds_remaining": s.contract.seconds_remaining, "checkpoint_seconds_remaining": s.contract.checkpoint_seconds_remaining, "main_signal": s.evidence.signal, "early_signal": s.early.signal, "final_signal": s.final.signal, "confidence": s.final.confidence, "up_probability": s.final.up_probability, "down_probability": s.final.down_probability, "regime": s.regime.regime, "agreement_status": s.final.agreement_status, "rationale": s.final.rationale, "early_direction_persistence": s.early_direction_persistence.model_dump()}

@app.get("/api/engines")
async def get_engines():
    if orchestrator.latest_snapshot is None: return {"status": "warming_up"}
    s = orchestrator.latest_snapshot
    return {"summary": s.engines.model_dump(), "evidence": s.evidence.model_dump(), "weakness": s.weakness.model_dump(), "absorption_reversal": s.absorption_reversal.model_dump(), "radar_leadership": s.radar_leadership.model_dump(), "regime": s.regime.model_dump(), "early": s.early.model_dump(), "early_direction_persistence": s.early_direction_persistence.model_dump(), "final": s.final.model_dump(), "forecast": s.forecast.model_dump()}

@app.get("/api/radar/leadership")
async def get_radar_leadership():
    if orchestrator.latest_snapshot is None:
        return {"status": "warming_up", "leadership": None}
    snap = orchestrator.latest_snapshot
    return {
        "contract_ticker": snap.contract.ticker,
        "seconds_remaining": snap.contract.seconds_remaining,
        "leadership": snap.radar_leadership.model_dump(),
        "aggression": {
            "buying_pressure_pct": snap.evidence.buying_pressure_pct,
            "selling_pressure_pct": snap.evidence.selling_pressure_pct,
            "trade_delta_60s": snap.evidence.trade_delta_60s,
        },
        "price_response": {
            "momentum_score": snap.evidence.momentum_score,
            "structure_bias": snap.evidence.structure_bias,
            "orderbook_imbalance": snap.evidence.orderbook_imbalance,
        },
        "absorption_reversal": snap.absorption_reversal.model_dump(),
    }


@app.get("/api/radar/win-probability")
async def get_settlement_win_radar():
    if orchestrator.latest_snapshot is None:
        return {"status": "warming_up", "settlement_win_radar": None}
    snap = orchestrator.latest_snapshot
    return {
        "contract_ticker": snap.contract.ticker,
        "seconds_remaining": snap.contract.seconds_remaining,
        "settlement_win_radar": snap.settlement_win_radar.model_dump(),
        "structure_hold": snap.structure_hold.model_dump(),
    }


@app.get("/api/radar/win-probability/stats")
async def get_settlement_win_radar_stats():
    return await asyncio.to_thread(ledger.get_settlement_win_radar_stats)


@app.get("/api/radar/win-probability/backtest")
async def get_settlement_win_radar_backtest():
    rows = await asyncio.to_thread(ledger.get_settlement_win_radar_backtest_rows)
    return evaluate_settlement_win_radar(rows)


@app.get("/api/radar/win-probability/shadow-backtest")
async def get_settlement_win_radar_shadow_backtest():
    """Compare persisted shadow decisions with baseline on the same verified cohort."""
    rows = await asyncio.to_thread(ledger.get_settlement_win_radar_backtest_rows)
    return evaluate_settlement_win_radar_shadow(rows)


@app.get("/api/engines/backtest")
async def get_engine_observation_backtest():
    """Read-only historical scoring of persisted engine observations."""
    rows = await asyncio.to_thread(ledger.get_engine_observation_backtest_rows)
    return evaluate_engine_observations(rows)

@app.get("/api/checkpoints/backtest")
async def get_checkpoint_comparison_backtest():
    """Compare immutable checkpoint forecasts on matched KALSHI_VERIFIED cohorts only."""
    rows = await asyncio.to_thread(ledger.get_checkpoint_comparison_rows)
    return evaluate_checkpoint_comparison(rows)


@app.get("/api/brti-reversal-gate/backtest/diagnostics")
async def get_brti_reversal_gate_backtest_diagnostics():
    """Return the latest in-process status of the read-only BRTI research replay."""
    return {
        "diagnostics_scope": "process_local_latest_run",
        **_BRTI_BACKTEST_DIAGNOSTICS,
    }


@app.get("/api/brti-reversal-gate/backtest")
async def get_brti_reversal_gate_backtest(
    min_persistence: int = Query(2, ge=1, le=10),
    max_gap_seconds: float = Query(60.0, gt=0, le=300),
):
    """Research-only replay; thresholds are adjustable for offline sensitivity analysis."""
    request_started = time.perf_counter()
    run_id = str(time.time_ns())
    _update_brti_backtest_diagnostics(
        status="running",
        stage="database_loading",
        run_id=run_id,
        started_at=iso_now(),
        finished_at=None,
        rows_loaded=None,
        load_seconds=None,
        evaluation_seconds=None,
        total_seconds=None,
        eligible_contracts=None,
        holdout_contracts=None,
        error_type=None,
        error_message=None,
        min_persistence=min_persistence,
        max_gap_seconds=max_gap_seconds,
    )
    logger.info(
        "BRTI reversal backtest started run_id=%s min_persistence=%s max_gap_seconds=%s",
        run_id,
        min_persistence,
        max_gap_seconds,
    )
    try:
        load_started = time.perf_counter()
        rows = await asyncio.to_thread(ledger.get_brti_reversal_gate_backtest_rows)
        load_seconds = time.perf_counter() - load_started
        _update_brti_backtest_diagnostics(
            stage="evaluation_pending",
            rows_loaded=len(rows),
            load_seconds=round(load_seconds, 3),
        )
        logger.info(
            "BRTI reversal backtest rows_loaded run_id=%s rows=%d load_seconds=%.3f",
            run_id,
            len(rows),
            load_seconds,
        )

        _update_brti_backtest_diagnostics(stage="evaluating")
        evaluation_started = time.perf_counter()
        result = await asyncio.to_thread(
            evaluate_brti_reversal_gate,
            rows,
            min_persistence=min_persistence,
            max_gap_seconds=max_gap_seconds,
        )
        evaluation_seconds = time.perf_counter() - evaluation_started
        total_seconds = time.perf_counter() - request_started
        _update_brti_backtest_diagnostics(
            status="completed",
            stage="completed",
            evaluation_seconds=round(evaluation_seconds, 3),
            total_seconds=round(total_seconds, 3),
            eligible_contracts=result.get("eligible_contracts_for_split"),
            holdout_contracts=result.get("holdout", {}).get("eligible_contracts"),
            finished_at=iso_now(),
        )
        logger.info(
            "BRTI reversal backtest completed run_id=%s rows=%d eligible_contracts=%s "
            "holdout_contracts=%s load_seconds=%.3f evaluation_seconds=%.3f total_seconds=%.3f",
            run_id,
            len(rows),
            result.get("eligible_contracts_for_split"),
            result.get("holdout", {}).get("eligible_contracts"),
            load_seconds,
            evaluation_seconds,
            total_seconds,
        )
        return result
    except Exception as exc:
        total_seconds = time.perf_counter() - request_started
        _update_brti_backtest_diagnostics(
            status="failed",
            stage="failed",
            total_seconds=round(total_seconds, 3),
            error_type=type(exc).__name__,
            error_message=str(exc)[:1000],
            finished_at=iso_now(),
        )
        logger.exception(
            "BRTI reversal backtest failed run_id=%s after %.3f seconds",
            run_id,
            total_seconds,
        )
        raise


@app.get("/api/early-direction-persistence/backtest")
async def get_early_direction_persistence_backtest():
    """Score early-direction persistence against verified Kalshi outcomes only."""
    rows = await asyncio.to_thread(ledger.get_engine_observation_backtest_rows)
    return evaluate_early_direction_persistence(rows)


@app.get("/api/radar/win-probability/history")
async def get_settlement_win_radar_history(limit: int = 100, contract_ticker: Optional[str] = None):
    rows = await asyncio.to_thread(
        ledger.get_settlement_win_radar_history, limit, contract_ticker
    )
    return {"observations": rows, "count": len(rows)}


@app.get("/api/forecast")
async def get_forecast():
    if orchestrator.latest_snapshot is None:
        return {"status": "warming_up", "forecast": None}
    snap = orchestrator.latest_snapshot
    return {
        "contract_ticker": snap.contract.ticker,
        "forecast": snap.forecast.model_dump(),
        "engine_status": snap.engines.engine_f_forecast,
    }


@app.post("/api/forecast/lock")
async def lock_forecast():
    try:
        # The orchestrator state lock may wait for an in-progress worker-thread
        # evaluation. Keep that wait off FastAPI's event loop.
        row = await asyncio.to_thread(orchestrator.lock_forecast)
        return {
            "ok": True,
            "lock": row,
            "forecast": orchestrator.latest_snapshot.forecast.model_dump(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/market")
async def get_market():
    if orchestrator.latest_snapshot is None: return {"status": "warming_up"}
    s = orchestrator.latest_snapshot
    return {"contract": s.contract.model_dump(), "live_price": s.evidence.live_price, "strike_price": s.contract.strike_price, "distance_from_strike": s.evidence.distance_from_strike, "buying_pressure_pct": s.evidence.buying_pressure_pct, "selling_pressure_pct": s.evidence.selling_pressure_pct, "trade_delta_60s": s.evidence.trade_delta_60s, "cvd_contract": s.evidence.cvd_contract, "orderbook_imbalance": s.evidence.orderbook_imbalance, "rsi_14": s.evidence.rsi_14, "momentum_score": s.evidence.momentum_score, "volatility_annualized": s.evidence.volatility_annualized}

@app.get("/api/feeds")
async def get_feeds():
    return {"feeds": [f.model_dump() for f in hub.get_feed_statuses()]}

@app.get("/api/multi-exchange")
async def get_multi_exchange():
    snapshot = hub.get_multi_exchange_snapshot()
    contract = orchestrator.active_contract
    snapshot["strike_price"] = contract.strike_price if contract else None

    reference_price = snapshot.get("reference_price")
    primary_spot_price = snapshot.get("primary_spot_price")
    official_brti_price = snapshot.get("official_brti_price")

    snapshot["reference_vs_primary_bps"] = (
        round(
            (float(reference_price) - float(primary_spot_price))
            / float(primary_spot_price)
            * 10000.0,
            4,
        )
        if reference_price is not None
        and primary_spot_price is not None
        and float(primary_spot_price) > 0
        else None
    )
    snapshot["reference_vs_brti_bps"] = (
        round(
            (float(reference_price) - float(official_brti_price))
            / float(official_brti_price)
            * 10000.0,
            4,
        )
        if reference_price is not None
        and official_brti_price is not None
        and float(official_brti_price) > 0
        else None
    )
    snapshot["reference_vs_strike_bps"] = (
        round(
            (float(reference_price) - float(contract.strike_price))
            / float(contract.strike_price)
            * 10000.0,
            4,
        )
        if reference_price is not None
        and contract
        and contract.strike_price > 0
        else None
    )
    return snapshot


@app.get("/api/multi-exchange/history")
async def get_multi_exchange_history(limit: int = Query(default=200, ge=1, le=1000)):
    observations = await asyncio.to_thread(ledger.get_multi_exchange_reference_history, limit)
    return {"observations": observations}

@app.get("/api/history")
async def get_history(limit: int = Query(default=50, ge=1, le=500)):
    predictions = await asyncio.to_thread(ledger.get_recent_predictions, limit)
    return {"predictions": [p.model_dump() for p in predictions]}

@app.get("/api/prediction-observations")
async def get_prediction_observations(limit: int = Query(default=100, ge=1, le=1000), contract_ticker: Optional[str] = None):
    observations = await asyncio.to_thread(
        ledger.get_recent_prediction_observations, limit, contract_ticker, True
    )
    return {"observations": observations}

@app.get("/api/absorption-reversal/history")
async def get_absorption_reversal_history(
    limit: int = Query(default=100, ge=1, le=2000),
    contract_ticker: Optional[str] = None,
):
    observations = await asyncio.to_thread(
        ledger.get_absorption_reversal_history, limit, contract_ticker
    )
    return {"observations": observations}


@app.get("/api/absorption-reversal/stats")
async def get_absorption_reversal_stats():
    return await asyncio.to_thread(ledger.get_absorption_reversal_stats)


@app.get("/api/scoreboard")
async def get_scoreboard():
    scoreboard = await asyncio.to_thread(ledger.get_scoreboard)
    return scoreboard.model_dump()

@app.get("/api/brti-cohorts")
async def get_brti_cohorts():
    report = await asyncio.to_thread(ledger.get_brti_cohort_report)
    return report

@app.get("/api/trades")
async def get_trades(limit: int = Query(default=30, ge=1, le=200)):
    trades = await asyncio.to_thread(ledger.get_recent_trades, limit)
    return {"trades": [t.model_dump() for t in trades]}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        await _register_websocket(websocket)
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        active_clients.discard(websocket)
        pending_ws_payloads.pop(websocket, None)
        sender_task = ws_send_tasks.pop(websocket, None)
        if sender_task is not None and not sender_task.done():
            sender_task.cancel()
            await asyncio.gather(sender_task, return_exceptions=True)

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" /><meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0" />
<title>SATSIGNAL BTC 15M</title>
<style>
  :root { --bg:#0b0f17; --panel:#131a26; --border:#1f2a3d; --text:#e6edf7; --muted:#8b9bb4; --up:#10b981; --up-bg:rgba(16,185,129,.14); --down:#ef4444; --down-bg:rgba(239,68,68,.14); --wait:#f59e0b; --wait-bg:rgba(245,158,11,.14); }
  * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",sans-serif; }
  body { background:radial-gradient(ellipse at 15% 0%,#172338 0%,var(--bg) 42%); color:var(--text); padding:14px; max-width:1600px; margin:0 auto; }
  .header { position:sticky; top:8px; z-index:20; backdrop-filter:blur(12px); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; padding:14px 16px; background:var(--panel); border:1px solid var(--border); border-radius:10px; margin-bottom:12px; }
  .title { font-size:1.1rem; font-weight:800; } .sub { font-size:.78rem; color:var(--muted); margin-top:2px; }
  .timers { display:flex; gap:16px; align-items:center; } .timer-box { text-align:right; }
  .big-val { font-size:1.65rem; font-weight:800; font-variant-numeric:tabular-nums; }
  .cp-val { font-size:1.15rem; font-weight:700; color:#38bdf8; font-variant-numeric:tabular-nums; }
  .health-val { font-size:.95rem; font-weight:800; color:var(--wait); font-variant-numeric:tabular-nums; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:12px; margin-bottom:12px; }
  .card { background:linear-gradient(155deg,rgba(24,33,49,.98),rgba(17,24,37,.98)); border:1px solid var(--border); border-radius:12px; padding:16px; box-shadow:0 8px 24px rgba(0,0,0,.16); transition:border-color .18s ease,transform .18s ease; } .card:hover { border-color:#344761; }
  .card h3 { font-size:.75rem; text-transform:uppercase; letter-spacing:.8px; color:var(--muted); margin-bottom:10px; display:flex; justify-content:space-between; }
  .badge { display:inline-block; padding:5px 12px; border-radius:6px; font-weight:800; font-size:.92rem; }
  .sig-UP { color:var(--up); background:var(--up-bg); border:1px solid var(--up); }
  .sig-DOWN { color:var(--down); background:var(--down-bg); border:1px solid var(--down); }
  .sig-WAIT { color:var(--wait); background:var(--wait-bg); border:1px solid var(--wait); }
  .bar-wrap { margin:8px 0; } .bar-label { display:flex; justify-content:space-between; font-size:.82rem; margin-bottom:4px; }
  .bar-track { height:10px; background:#1e293b; border-radius:99px; overflow:hidden; }
  .bar-fill-up { height:100%; background:var(--up); transition:width .25s ease; }
  .bar-fill-down { height:100%; background:var(--down); transition:width .25s ease; }
  .kv { display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px solid rgba(255,255,255,.04); font-size:.84rem; gap:8px; }
  .kv:last-child { border-bottom:none; } .kv span:first-child { color:var(--muted); } .kv span:last-child { font-weight:600; text-align:right; }
  .feed-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
  .st-LIVE,.st-ACTIVE,.st-ACTIVE_WINDOW,.st-RUNNING { background:var(--up); } .st-FALLBACK,.st-MONITORING,.st-RESTARTING { background:var(--wait); } .st-STALE,.st-UNAVAILABLE,.st-DEGRADED_FEED,.st-SOURCE_MISMATCH,.st-STOPPED { background:var(--down); }
  table { width:100%; border-collapse:separate; border-spacing:0; font-size:.8rem; } th,td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); white-space:nowrap; } th { position:sticky; top:0; z-index:2; background:#182234; color:#b9c8dc; font-size:.74rem; text-transform:uppercase; letter-spacing:.04em; } tbody tr:hover { background:rgba(56,189,248,.055); }
  .table-wrap { overflow-x:auto; } .rationale { margin-top:10px; font-size:.82rem; color:#cbd5e1; line-height:1.4; } a.api-link { color:#38bdf8; text-decoration:none; font-weight:600; }
</style>
</head>
<body>
  <div class="header">
    <div><div class="title">SATSIGNAL BTC 15M</div><div class="sub" id="contract-meta">Connecting... | <a class="api-link" href="/docs" target="_blank">API Docs (/docs)</a></div></div>
    <div class="timers"><div class="timer-box"><div class="cp-val" id="cp-countdown">--:--</div><div class="sub">Checkpoint (3m)</div></div><div class="timer-box"><div class="big-val" id="countdown">--:--</div><div class="sub" id="server-time">Settlement</div></div><div class="timer-box"><div class="health-val" id="system-health">CHECKING</div><div class="sub" id="market-health">Market data status</div><div class="sub" id="resource-health">CPU / RAM telemetry loading</div></div></div>
  </div>
  <div class="card" id="market-control-summary" style="margin-bottom:12px;border:1px solid #334155;">
    <h3>MARKET CONTROL — WHO HAS THE EDGE? <span id="mc-status" class="badge sig-WAIT">BUILDING</span></h3>
    <div class="kv"><span>Evidence control</span><span id="mc-leader">NO CLEAR LEADER</span></div>
    <div class="kv"><span>Settlement-side estimate (official BRTI)</span><span id="mc-settlement">WAIT · unavailable</span></div>
    <div class="kv"><span>Trade permission</span><span id="mc-action">WAIT</span></div>
    <div class="divider"></div>
    <div class="kv"><span>Official BRTI vs strike</span><span id="mc-brti">--</span></div>
    <div class="kv"><span>Primary aggressive flow</span><span id="mc-flow">--</span></div>
    <div class="kv"><span>Cross-venue flow</span><span id="mc-venues">--</span></div>
    <div class="kv"><span>Confirmed structure</span><span id="mc-structure">--</span></div>
    <div class="divider"></div>
    <div class="kv"><span>Why trade is waiting</span><span id="mc-blocker">--</span></div>
    <div class="rationale" id="mc-explanation">Waiting for current contract evidence.</div>
    <div class="rationale">Existing readings only; no new score, forecast change, or trade permission. Developing leadership is not confirmed control.</div>
  </div>
  <div class="grid">
    <div class="card">
      <h3>Final Decision (Engine E) <span id="ws-status" style="color:var(--wait)">CONNECTING</span></h3>
      <div style="display:flex;align-items:center;justify-content:space-between;"><span id="final-badge" class="badge sig-WAIT">WAIT</span><span class="big-val" id="final-conf">50.0%</span></div>
      <div class="bar-wrap" style="margin-top:12px;"><div class="bar-label"><span style="color:var(--up)">Stability-smoothed UP (display only)</span><span id="up-prob">50.0%</span></div><div class="bar-track"><div id="up-bar" class="bar-fill-up" style="width:50%"></div></div></div>
      <div class="bar-wrap"><div class="bar-label"><span style="color:var(--down)">Stability-smoothed DOWN (display only)</span><span id="down-prob">50.0%</span></div><div class="bar-track"><div id="down-bar" class="bar-fill-down" style="width:50%"></div></div></div>
      <div class="kv"><span>Qualified Forecast Direction</span><span id="directional-signal">WAIT</span></div>
      <div class="kv"><span>Qualified Engine E model probabilities</span><span id="qualified-probabilities">--</span></div>
      <div class="rationale" id="final-rationale">Awaiting initial live market ticks...</div>
    </div>
    <div class="card">
      <h3>Contract & Price Telemetry</h3>
      <div class="kv"><span>Live BTC Price</span><span id="live-price">--</span></div>
      <div class="kv"><span>Official Strike Price</span><span id="strike-price">--</span></div>
      <div class="kv"><span>Strike Source</span><span id="strike-src">--</span></div>
      <div class="kv"><span>Kalshi YES bid / ask</span><span id="kalshi-yes-quotes">--</span></div>
      <div class="kv"><span>Kalshi implied UP probability</span><span id="kalshi-up-prob">--</span></div>
      <div class="kv"><span>Kalshi vs SATSIGNAL forecast (comparison only)</span><span id="kalshi-vs-forecast">--</span></div>
      <div class="kv"><span>Spot distance vs strike</span><span id="strike-dist">--</span></div>
      <div class="kv"><span>Official BRTI distance vs strike</span><span id="brti-strike-dist">UNAVAILABLE</span></div>
      <div class="kv"><span>Market Regime</span><span id="regime-val">--</span></div>
      <div class="kv"><span>Engine Agreement</span><span id="agreement-val">--</span></div>
    </div>
    <div class="card">
      <h3>Six Specialized Intelligence Engines</h3>
      <div class="kv"><span><i class="feed-dot st-ACTIVE"></i>Engine A (Evidence)</span><span id="eng-a">--</span></div>
      <div class="kv"><span><i id="dot-b" class="feed-dot st-ACTIVE"></i>Engine B (Weakness)</span><span id="eng-b">--</span></div>
      <div class="kv"><span><i class="feed-dot st-ACTIVE"></i>Engine C (Regime)</span><span id="eng-c">--</span></div>
      <div class="kv"><span><i class="feed-dot st-ACTIVE"></i>Engine D (Early)</span><span id="eng-d">--</span></div>
      <div class="kv"><span><i class="feed-dot st-ACTIVE"></i>Engine E (Final)</span><span id="eng-e">--</span></div>
      <div class="kv"><span><i class="feed-dot st-ACTIVE"></i>Engine F (Forecast)</span><span id="eng-f">--</span></div>
      <div class="rationale" id="engine-notes"></div>
    </div>
    <div class="card" id="early-direction-persistence">
      <h3>Early Direction Persistence <span id="persistence-status" class="badge sig-WAIT">WAIT</span></h3>
      <div class="kv"><span>Immutable early direction</span><span id="persistence-original">WAIT</span></div>
      <div class="kv"><span>Current persistence support</span><span id="persistence-score">--</span></div>
      <div class="kv"><span>Evidence coverage</span><span id="persistence-coverage">0%</span></div>
      <div class="kv"><span>Time observed / remaining</span><span id="persistence-time">--</span></div>
      <div class="kv"><span>Continuous opposing evidence</span><span id="persistence-opposing">0s</span></div>
      <div class="rationale" id="persistence-rationale">Waiting for the first qualified early direction.</div>
      <div class="rationale">Research monitor only. It does not change the original signal, forecast, or trade lock. Support score is not a calibrated probability.</div>
    </div>
    <div class="card" id="engine-f-card">
      <h3>Engine F — Separate Forecast Model</h3>
      <div class="kv"><span>Unified actionable verdict</span><span id="forecast-badge" class="badge sig-WAIT">WAIT</span></div>
      <div class="kv"><span>Independent research vote (not an actionable trade)</span><span id="forecast-model-vote">WAIT</span></div>
      <div class="kv"><span>Research lock eligibility</span><span id="forecast-research-status">--</span></div>
      <div class="kv"><span>Model confidence</span><span id="forecast-conf" class="big-val">50.0%</span></div>
      <div class="bar-wrap"><div class="bar-label"><span>Live forecast confidence</span><span id="forecast-confidence-label">0.0%</span></div><div class="bar-track"><div id="forecast-confidence-bar" class="bar-fill-up" style="width:0%"></div></div></div>
      <div class="kv"><span>Confidence captured at lock</span><span id="forecast-locked-confidence">--</span></div>
      <div class="kv"><span>Model UP probability</span><span id="forecast-up">50.0%</span></div>
      <div class="kv"><span>Model DOWN probability</span><span id="forecast-down">50.0%</span></div>
      <div class="kv"><span>Settled F calibration</span><span id="forecast-calibration">0 / 30 locks</span></div>
      <div class="rationale" id="forecast-rationale">Waiting for live inputs.</div>
      <div class="kv"><span>Forecast lock</span><span id="forecast-lock-status">NOT LOCKED</span></div>
      <button id="forecast-lock-button" type="button" disabled style="width:100%;margin-top:12px;padding:11px;border:1px solid #38bdf8;border-radius:8px;background:#0c4a6e;color:#e0f2fe;font-weight:800;cursor:pointer;">Lock Engine F Forecast</button>
      <div class="rationale" id="forecast-lock-note">Manual Engine F lock is separate from Engine E and does not place a trade.</div>
    </div>
    <div class="card" id="settlement-win-radar">
      <h3>Settlement Win Radar <span id="win-radar-status" class="badge sig-WAIT">WAITING</span></h3>
      <div class="kv"><span>Most likely settlement winner</span><span id="win-radar-signal" class="badge sig-WAIT">WAIT</span></div>
      <div class="kv"><span>UP win probability</span><span id="win-radar-up">50.0%</span></div>
      <div class="kv"><span>DOWN win probability</span><span id="win-radar-down">50.0%</span></div>
      <div class="kv"><span>Official BRTI / strike</span><span id="win-radar-prices">--</span></div>
      <div class="kv"><span>Distance / expected remaining move</span><span id="win-radar-risk">--</span></div>
      <div class="kv"><span>Lead cushion / strength</span><span id="win-radar-cushion">--</span></div>
      <div class="kv"><span>BRTI trend (15s / 60s)</span><span id="win-radar-trend">--</span></div>
      <div class="rationale" id="win-radar-rationale">Waiting for official BRTI history for this contract.</div>
      <div class="divider"></div>
      <h3>Structure Hold / Failure <span id="structure-hold-state" class="badge sig-WAIT">UNCERTAIN</span></h3>
      <div class="kv"><span>Structure direction</span><span id="structure-hold-signal" class="badge sig-WAIT">WAIT</span></div>
      <div class="kv"><span>Structure score / quality</span><span id="structure-hold-score">0.00 / 0%</span></div>
      <div class="kv"><span>Higher high / higher low</span><span id="structure-hold-hhhl">-- / --</span></div>
      <div class="kv"><span>Lower high / lower low</span><span id="structure-hold-lhll">-- / --</span></div>
      <div class="kv"><span>Recent range break</span><span id="structure-hold-break">NONE</span></div>
      <div class="kv"><span>Structure trend (15s / 60s)</span><span id="structure-hold-trend">--</span></div>
      <div class="rationale" id="structure-hold-rationale">Waiting for enough fresh official BRTI structure history.</div>
      <div class="rationale">Independent settlement-outcome research. Direction uses official BRTI, strike distance, remaining time and BRTI movement. Observed BTC volatility is used only to estimate remaining movement risk. No buying/selling pressure, trades, CVD, order book, or Engine E/F decisions are used. Probabilities are uncalibrated model estimates. Verified Kalshi settlements are recorded separately to measure accuracy and Brier score.</div>
    </div>
    <div class="card" id="checkpoint-lifecycle">
      <h3>10m / 7m / 5m Checkpoint Ledger</h3>
      <div class="rationale">These research checkpoints are recorded separately from the official immutable prediction lock. A 5-minute backup is recorded only when the primary was passed or not confirmed.</div>
      <div id="checkpoint-scoreboard" class="kv">Waiting for checkpoint records.</div>
      <div id="checkpoint-records" class="rationale">No checkpoint recorded for this contract yet.</div>
      <div class="divider"></div>
      <h4>Verified Kalshi Outcome Comparison</h4>
      <div id="checkpoint-comparison-summary" class="rationale">Loading matched-cohort settlement results...</div>
      <div id="checkpoint-comparison-status" class="rationale">Waiting for first refresh.</div>
      <div class="table-wrap" style="margin-top:10px;">
        <table>
          <thead><tr><th>Cohort</th><th>Checkpoint</th><th>Contracts</th><th>UP/DOWN Calls</th><th>Wins / Losses</th><th>Accuracy</th><th>Coverage</th><th>WAIT Passes</th></tr></thead>
          <tbody id="checkpoint-comparison-body"><tr><td colspan="8">Loading verified settlement comparison...</td></tr></tbody>
        </table>
      </div>
      <div id="checkpoint-comparison-transitions" class="rationale"></div>
      <div class="rationale">Only official KXBTC15M records with KALSHI_VERIFIED settlements count. WAIT is a pass, not a loss. Small samples are limited evidence; this panel is historical research only and never controls live predictions. <a class="api-link" href="/api/checkpoints/backtest" target="_blank" rel="noopener">Raw comparison JSON</a>.</div>
    </div>
    <div class="card" id="checkpoint-shadow-guard">
      <h3>SHADOW GUARD <span id="shadow-guard-status" class="badge sig-WAIT">WAITING</span></h3>
      <div class="rationale">Research-only checkpoint filter. It records eligible directional candidates and rejected candidates as WAIT. It never changes the live prediction, immutable lock, or trade actionability.</div>
      <div class="kv"><span>Policy</span><span id="shadow-guard-policy">CHECKPOINT_SHADOW_GUARD_V1</span></div>
      <div class="kv"><span>Recorded candidates</span><span id="shadow-guard-observed">0</span></div>
      <div class="kv"><span>Eligible / rejected</span><span id="shadow-guard-eligible">0 / 0</span></div>
      <div class="kv"><span>Verified shadow wins / losses</span><span id="shadow-guard-record">0 / 0</span></div>
      <div class="kv"><span>Verified shadow accuracy</span><span id="shadow-guard-accuracy">--</span></div>
      <div class="kv"><span>Awaiting verified settlement</span><span id="shadow-guard-pending">0</span></div>
      <div class="kv"><span>Latest candidate</span><span id="shadow-guard-latest">WAIT</span></div>
      <div class="table-wrap" style="margin-top:10px;">
        <table>
          <thead><tr><th>Checkpoint</th><th>Observed</th><th>Eligible</th><th>Rejected</th><th>Wins</th><th>Losses</th><th>Accuracy</th></tr></thead>
          <tbody id="shadow-guard-breakdown"><tr><td colspan="7">Waiting for shadow records.</td></tr></tbody>
        </table>
      </div>
      <div class="rationale">Accuracy is calculated only from canonical Kalshi contracts with KALSHI_VERIFIED settlements. Small samples are descriptive, not proof of predictive improvement.</div>
    </div>
    <div class="card">
      <h3>Order Flow & Microstructure</h3>
      <div class="bar-wrap"><div class="bar-label"><span style="color:var(--up)">Buying Pressure</span><span id="buy-pct">50%</span></div><div class="bar-track"><div id="buy-bar" class="bar-fill-up" style="width:50%"></div></div></div>
      <div class="bar-wrap"><div class="bar-label"><span style="color:var(--down)">Selling Pressure</span><span id="sell-pct">50%</span></div><div class="bar-track"><div id="sell-bar" class="bar-fill-down" style="width:50%"></div></div></div>
      <div class="kv"><span>Trade Sample Quality (60s)</span><span id="flow-sample">--</span></div>
      <div class="kv"><span>Trade Flow Integrity (60s)</span><span id="flow-integrity">WARMING / UNVERIFIED</span></div>
      <div class="kv"><span>60s Delta / Contract CVD</span><span id="delta-cvd">--</span></div>
      <div class="kv"><span>Verified CVD Directional Score</span><span id="cvd-bias-score">--</span></div>
      <div class="kv"><span>Contract CVD History</span><span id="cvd-history-status">PARTIAL / WARMING</span></div>
      <div class="kv"><span>Order-Book Imbalance</span><span id="obi-val">--</span></div>
      <div class="kv"><span>Large-Order Bias</span><span id="large-order-bias">--</span></div>
      <div class="kv"><span>Price Structure</span><span id="structure-bias">--</span></div>
      <div class="kv"><span>Absorption Response</span><span id="absorption-response">--</span></div>
      <div class="kv"><span>Momentum / RSI(14)</span><span id="mom-rsi">--</span></div>
      <div class="kv"><span>Annualized Volatility</span><span id="vol-val">--</span></div>
    </div>
    <div class="card" id="absorption-reversal-intelligence">
      <h3>Absorption & Reversal Intelligence <span id="ar-status" class="badge sig-WAIT">WARMING</span></h3>
      <div class="kv"><span>Classification</span><span id="ar-classification">INSUFFICIENT HISTORY</span></div>
      <div class="kv"><span>Research directional bias</span><span id="ar-bias">WAIT</span></div>
      <div class="kv"><span>Absorption strength / confidence</span><span id="ar-strength">0 / 0</span></div>
      <div class="kv"><span>15s aggressive buys / sells</span><span id="ar-flow">--</span></div>
      <div class="kv"><span>Trade count / flow dominance</span><span id="ar-quality">--</span></div>
      <div class="kv"><span>Prior / current price response</span><span id="ar-price-response">--</span></div>
      <div class="kv"><span>Price response vs aggressor</span><span id="ar-aligned-response">--</span></div>
      <div class="kv"><span>Reversal confirmation</span><span id="ar-confirmation">WAITING</span></div>
      <div class="rationale" id="ar-rationale">Waiting for aligned 15-second aggressor-flow and price-response history.</div>
      <div class="rationale">Hypothesis snapshots vs verified Kalshi settlement: <span id="ar-scored">Awaiting settlements</span></div>
      <div class="rationale">Confirmed reversal snapshots vs verified Kalshi settlement: <span id="ar-confirmed-scored">Awaiting settlements</span></div>
      <div class="rationale">SATSIGNAL direction is decided from its own validated evidence: official BRTI vs strike, time remaining, volatility, trade flow, price response, structure, absorption and independent venue evidence. Kalshi YES/NO odds are displayed only as an external comparison; they cannot choose, veto, or rewrite SATSIGNAL's direction. Agreement is confirmation; disagreement is a warning to review, not a command to follow Kalshi. Provisional leadership, stale feeds, and incomplete evidence cannot create a direction. Official BRTI, feed-health, and settlement safeguards remain in force.</div>
      <div class="kv"><span>Dominant aggressor</span><span id="radar-aggressor">WAIT</span></div>
      <div class="kv"><span>Developing leader (early read)</span><span id="radar-developing-leader">WAIT</span></div>
      <div class="kv"><span>Early read / raw quality</span><span id="radar-leadership-state">NO CLEAR LEADER</span></div>
      <div class="kv"><span>Leader persistence / candidate</span><span id="radar-leader-stability">--</span></div>
      <div class="kv"><span>Confirmed market control</span><span id="radar-control">WAIT</span></div>
      <div class="kv"><span>Control persistence / candidate</span><span id="radar-control-stability">--</span></div>
      <div class="kv"><span>Raw composite control margin</span><span id="radar-raw-control-margin">--</span></div>
      <div class="kv"><span>Kalshi implied UP (YES) probability</span><span id="radar-kalshi-prob">--</span></div>
      <div class="kv"><span>Kalshi market read (comparison only)</span><span id="radar-kalshi-read">--</span></div>
      <div class="kv"><span>Cross-venue 15s flow consensus</span><span id="radar-cross-venue">WAIT</span></div>
      <div class="kv"><span>Fresh venues / median delta ratio</span><span id="radar-cross-venue-quality">--</span></div>
      <div class="kv"><span>UP / DOWN control score</span><span id="radar-control-scores">--</span></div>
      <div class="divider"></div>
      <h4>Who Is Winning — Evidence Explanation</h4>
      <div class="kv"><span>Current assessment</span><span id="radar-who-winning">NO CONFIRMED LEADER</span></div>
      <div class="kv"><span>BTC spot vs Kalshi strike</span><span id="radar-price-position">--</span></div>
      <div class="kv"><span>Official BRTI vs strike</span><span id="radar-brti-position">--</span></div>
      <div class="kv"><span>Aggressive flow evidence</span><span id="radar-flow-evidence">--</span></div>
      <div class="kv"><span>Price response / absorption</span><span id="radar-price-response-evidence">--</span></div>
      <div class="kv"><span>Independent venue check</span><span id="radar-venue-evidence">--</span></div>
      <div class="rationale" id="radar-why-summary">Waiting for fresh evidence. A developing leader is not confirmed control.</div>
      <div class="kv"><span>Control margin / sample quality</span><span id="radar-control-quality">--</span></div>
      <div class="rationale" id="radar-control-rationale">Waiting for verified trade flow and price response.</div>
      <div class="divider"></div>
      <h4>Market Control — Evidence Families</h4>
      <div class="rationale">Each row groups correlated inputs into one evidence family. These are diagnostic readings, not independent probabilities or extra votes. Absorption is shown separately as an adjustment.</div>
      <div id="radar-family-breakdown">
        <div class="kv"><span>Aggressive flow</span><span>WAITING FOR DATA</span></div>
        <div class="kv"><span>Price response</span><span>WAITING FOR DATA</span></div>
        <div class="kv"><span>Passive liquidity</span><span>WAITING FOR DATA</span></div>
      </div>
      <div class="kv"><span>Absorption adjustment (separate)</span><span id="radar-absorption-adjustment">--</span></div>
      <div class="kv"><span>Control persistence state</span><span id="radar-control-persistence-summary">--</span></div>
    </div>
  </div>
  <div class="grid">
    <div class="card">
      <h3>Performance Scoreboard & Paper Portfolio</h3>
      <div class="kv"><span>Execution Mode</span><span id="sb-mode">PAPER</span></div>
      <div class="kv"><span>Bankroll / Realized P&L</span><span id="sb-pnl">$1,000.00 ($0.00)</span></div>
      <div class="kv"><span>Predictions / Pending</span><span id="sb-total">0 / 0</span></div>
      <div class="kv"><span>Final Engine (W / L / Accuracy)</span><span id="sb-final">0 / 0 / --</span></div>
      <div class="kv"><span>Main Engine (W / L / Accuracy)</span><span id="sb-main">0 / 0 / --</span></div>
      <div class="kv"><span>Early Engine (W / L / Accuracy)</span><span id="sb-early">0 / 0 / --</span></div>
      <div class="kv"><span>Early Engine Checkpoint (W / L / Accuracy)</span><span id="sb-early-checkpoint">0 / 0 / --</span></div>
      <div class="kv"><span>Engine F Research (W / L / Accuracy)</span><span id="sb-forecast">0 / 0 / --</span></div>
      <div class="kv"><span>Engine F Official BRTI Cohort</span><span id="sb-forecast-brti">0 / 0 / --</span></div>
      <div class="kv"><span>Engine F Tape-only Cohort</span><span id="sb-forecast-tape">0 / 0 / --</span></div>
      <div class="kv"><span>Kalshi Market at F Lock</span><span id="sb-kalshi-market">Awaiting matched settlements</span></div>
      <div class="kv"><span>Brier Calibration Score</span><span id="sb-brier">Awaiting verified settlements</span></div>
      <div class="kv"><span>Protective WAITs</span><span id="sb-waits">0</span></div>
    </div>
    <div class="card"><h3>Live Data Feed Health</h3><div id="feeds-list"></div></div>
    <div class="card">
      <h3>Synthetic Benchmark <span id="mx-status" style="color:var(--wait)">WAITING</span></h3>
      <div class="kv"><span>Benchmark quality / prediction use</span><span id="mx-quality">Waiting for 2 agreeing USD venues</span></div>
      <div class="kv"><span>Consolidated USD Reference</span><span id="mx-price">Waiting for 2 USD venues</span></div>
      <div class="kv"><span>Contributing Venues</span><span id="mx-venues">--</span></div>
      <div class="kv"><span>Individual Venue Health</span><span id="mx-venue-health">--</span></div>
      <div class="kv"><span>Bid Liquidity (±0.25%)</span><span id="mx-bid-depth">--</span></div>
      <div class="kv"><span>Ask Liquidity (±0.25%)</span><span id="mx-ask-depth">--</span></div>
      <div class="kv"><span>Consolidated Imbalance</span><span id="mx-imbalance">--</span></div>
      <div class="kv"><span>Cross-Venue Aggressor Delta (15s / 60s)</span><span id="mx-flow-delta">--</span></div>
      <div class="kv"><span>60s Buy / Sell Volume (BTC)</span><span id="mx-flow-volume">--</span></div>
      <div class="kv"><span>60s Flow Sources</span><span id="mx-flow-sources">--</span></div>
      <div class="kv"><span>Reference vs Primary Spot</span><span id="mx-primary-diff">--</span></div>
      <div class="kv"><span>Reference vs Official BRTI</span><span id="mx-brti-diff">--</span></div>
      <div class="kv"><span>Reference vs Contract Strike</span><span id="mx-strike-diff">--</span></div>
      <div class="rationale" id="mx-method">Independent reference. Does not influence predictions.</div>
    </div>

  </div>
  <div class="card" style="margin-bottom:12px;">
    <h3>Production Storage & Data Integrity <span id="storage-health-status" style="color:var(--wait)">CHECKING</span></h3>
    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(180px,1fr));margin:0;">
      <div>
        <div class="kv"><span>Active Backend</span><span id="storage-backend">--</span></div>
        <div class="kv"><span>Database File</span><span id="storage-file">--</span></div>
        <div class="kv"><span>Journal Mode</span><span id="storage-journal">--</span></div>
      </div>
      <div>
        <div class="kv"><span>Integrity Check</span><span id="storage-integrity">--</span></div>
        <div class="kv"><span>Persistent Volume</span><span id="storage-persistence">--</span></div>
        <div class="kv"><span>Database Size</span><span id="storage-size">--</span></div>
        <div class="kv"><span>Database Quota</span><span id="storage-quota">--</span></div>
      </div>
      <div>
        <div class="kv"><span>Prediction Records</span><span id="storage-predictions">--</span></div>
        <div class="kv"><span>Radar Observations</span><span id="storage-observations">--</span></div>
        <div class="kv"><span>Absorption / Reversal Events</span><span id="storage-absorption-observations">--</span></div>
        <div class="kv"><span>Engine F Locks</span><span id="storage-forecast-locks">--</span></div>
        <div class="kv"><span>Paper Trades / Exchange</span><span id="storage-trades-exchange">--</span></div>
      </div>
      <div>
        <div class="kv"><span>Settlement-win Radar Size</span><span id="storage-size-settlement-radar">--</span></div>
        <div class="kv"><span>Multi-exchange History Size</span><span id="storage-size-multi-exchange">--</span></div>
        <div class="kv"><span>Prediction History Size</span><span id="storage-size-prediction-history">--</span></div>
        <div class="kv"><span>Leadership Raw Size</span><span id="storage-size-leadership-raw">--</span></div>
        <div class="kv"><span>Absorption / Reversal Size</span><span id="storage-size-absorption">--</span></div>
      </div>
    </div>
    <div class="rationale" id="storage-note">Live read-only storage diagnostics. This panel does not change the active database or prediction logic.</div>
  </div>
  <div class="card" style="margin-bottom:12px;"><h3>Paper Execution Ledger</h3><div class="table-wrap"><table><thead><tr><th>Time</th><th>Mode</th><th>Contract</th><th>Side</th><th>Qty</th><th>Entry</th><th>Quote Source</th><th>Fee</th><th>Edge</th><th>Status</th><th>P&L</th></tr></thead><tbody id="trades-body"></tbody></table></div></div>
  <div class="card"><h3>Persistent Prediction History</h3><div class="table-wrap"><table><thead><tr><th>Time (UTC)</th><th>Record</th><th>Contract</th><th>Strike</th><th>BTC @ Pred</th><th>Rem</th><th>Main</th><th>Early</th><th>Final</th><th>Prob</th><th>Outcome</th><th>Source</th><th>Result</th></tr></thead><tbody id="history-body"></tbody></table></div></div>
<script>
  const fmtUSD = (v) => v == null ? "--" : "$" + Number(v).toLocaleString("en-US", {minimumFractionDigits:2, maximumFractionDigits:2});
  const sigBadge = (s) => `<span class="badge sig-${s}" style="padding:2px 7px;font-size:.74rem;">${s}</span>`;
  const fmtClock = (sec) => { const s = Math.max(0, Math.floor(sec || 0)); return `${String(Math.floor(s/60)).padStart(2,"0")}:${String(s%60).padStart(2,"0")}`; };
  // Contract timers run from absolute server timestamps and a monotonic local
  // clock. The server anchor is refreshed independently; WebSocket snapshots
  // never reset the running timer using a whole-second ISO timestamp.
  let contractCloseEpochMs = null;
  let contractOpenEpochMs = null;
  let serverClockAnchorEpochMs = null;
  let serverClockAnchorPerfMs = null;
  let clockSyncRunning = false;
  const CHECKPOINT_SECONDS = 180;
  let forecastLockPending = false;
  let forecastLockReady = false;
  function estimatedServerNowMs() {
    if (serverClockAnchorEpochMs !== null && serverClockAnchorPerfMs !== null) {
      return serverClockAnchorEpochMs + (performance.now() - serverClockAnchorPerfMs);
    }
    return Date.now();
  }
  async function syncServerClock() {
    if (clockSyncRunning) return;
    clockSyncRunning = true;
    const started = performance.now();
    try {
      const response = await fetch("/api/time", {cache:"no-store"});
      if (!response.ok) throw new Error("Server clock endpoint unavailable");
      const payload = await response.json();
      const finished = performance.now();
      const serverEpochMs = Number(payload.server_time_epoch_ms);
      if (!Number.isFinite(serverEpochMs) || serverEpochMs <= 0) throw new Error("Invalid server clock response");
      // Use the request midpoint to compensate for network transit time.
      serverClockAnchorEpochMs = serverEpochMs + ((finished - started) / 2);
      serverClockAnchorPerfMs = (started + finished) / 2;
      tickTimers();
    } catch (error) {
      // Keep the previous anchor during transient sync failures.
    } finally {
      clockSyncRunning = false;
    }
  }
  function tickTimers() {
    if (contractCloseEpochMs === null || contractOpenEpochMs === null) return;
    const serverNowMs = estimatedServerNowMs();
    const remaining = Math.max(0, (contractCloseEpochMs - serverNowMs) / 1000);
    const elapsed = Math.max(0, (serverNowMs - contractOpenEpochMs) / 1000);
    const checkpointElapsed = elapsed % CHECKPOINT_SECONDS;
    const checkpointRemaining = checkpointElapsed < 0.5
      ? CHECKPOINT_SECONDS : CHECKPOINT_SECONDS - checkpointElapsed;
    document.getElementById("countdown").textContent = fmtClock(remaining);
    document.getElementById("cp-countdown").textContent = fmtClock(checkpointRemaining);
  }
  function renderCheckpointShadowPanel(predictions, scoreboard) {
    const rows = Array.isArray(scoreboard) ? scoreboard : [];
    const observed = rows.reduce((sum, row) => sum + Number(row.shadow_policy_observed || 0), 0);
    const eligible = rows.reduce((sum, row) => sum + Number(row.shadow_eligible || 0), 0);
    const rejected = rows.reduce((sum, row) => sum + Number(row.shadow_passes || 0), 0);
    const pending = rows.reduce((sum, row) => sum + Number(row.shadow_pending || 0), 0);
    const wins = rows.reduce((sum, row) => sum + Number(row.shadow_wins || 0), 0);
    const losses = rows.reduce((sum, row) => sum + Number(row.shadow_losses || 0), 0);
    const scored = wins + losses;
    const accuracy = scored ? (wins / scored * 100).toFixed(1) + "%" : "--";
    const status = observed ? "ACTIVE" : "WAITING";
    const statusEl = document.getElementById("shadow-guard-status");
    statusEl.textContent = status;
    statusEl.className = "badge " + (observed ? "sig-UP" : "sig-WAIT");
    document.getElementById("shadow-guard-observed").textContent = observed;
    document.getElementById("shadow-guard-eligible").textContent = eligible + " / " + rejected;
    document.getElementById("shadow-guard-record").textContent = wins + " / " + losses;
    document.getElementById("shadow-guard-accuracy").textContent = accuracy + " (" + scored + " verified)";
    document.getElementById("shadow-guard-pending").textContent = pending;
    const labels = {PRIMARY_10M:"10m Primary", CONFIRM_7M:"7m Confirmation", BACKUP_5M:"5m Backup"};
    const latest = (Array.isArray(predictions) ? predictions : [])
      .map(row => ({row, candidate:row.payload?.checkpoint_shadow_candidate_v1}))
      .filter(item => item.candidate && typeof item.candidate === "object")
      .sort((a,b) => Number(b.row.epoch_ts || 0) - Number(a.row.epoch_ts || 0))[0];
    const latestEl = document.getElementById("shadow-guard-latest");
    if (latest) {
      const candidate = latest.candidate;
      const signal = candidate.signal || "WAIT";
      const eligibleText = candidate.eligible === true ? "ELIGIBLE" : "REJECTED";
      latestEl.textContent = (labels[latest.row.checkpoint_type] || latest.row.checkpoint_type)
        + " · " + signal + " · " + eligibleText
        + (candidate.confidence == null ? "" : " · " + Number(candidate.confidence).toFixed(1) + "%");
      latestEl.className = "badge sig-" + (signal === "UP" || signal === "DOWN" ? signal : "WAIT");
    } else {
      latestEl.textContent = "No candidate on current contract";
      latestEl.className = "";
    }
    const body = document.getElementById("shadow-guard-breakdown");
    body.innerHTML = rows.filter(row => labels[row.checkpoint_type]).map(row => {
      const scoredCount = Number(row.shadow_scored || 0);
      const rowAccuracy = row.shadow_accuracy_pct == null ? "--" : Number(row.shadow_accuracy_pct).toFixed(1) + "%";
      const rejectedCount = Number(row.shadow_passes || 0);
      return "<tr><td>" + labels[row.checkpoint_type] + "</td>"
        + "<td>" + Number(row.shadow_policy_observed || 0) + "</td>"
        + "<td>" + Number(row.shadow_eligible || 0) + "</td>"
        + "<td>" + rejectedCount + "</td>"
        + "<td>" + Number(row.shadow_wins || 0) + "</td>"
        + "<td>" + Number(row.shadow_losses || 0) + "</td>"
        + "<td>" + rowAccuracy + " (" + scoredCount + ")</td></tr>";
    }).join("") || '<tr><td colspan="7">Waiting for shadow records.</td></tr>';
  }

  function renderCheckpointPanel(predictions, scoreboard) {
    renderCheckpointShadowPanel(predictions, scoreboard);
    const scoreEl = document.getElementById("checkpoint-scoreboard");
    const recordsEl = document.getElementById("checkpoint-records");
    const labels = {PRIMARY_10M:"10m Primary", CONFIRM_7M:"7m Confirmation", BACKUP_5M:"5m Backup", REVERSAL_WARNING:"Reversal Warning", SETTLEMENT_2M:"2m Settlement Evidence"};
    const scores = Array.isArray(scoreboard) ? scoreboard : [];
    scoreEl.textContent = scores.length
      ? scores.map(row => {
          const accuracy = row.accuracy_pct == null ? "--" : Number(row.accuracy_pct).toFixed(1) + "%";
          const brier = row.brier_score == null ? "--" : Number(row.brier_score).toFixed(3);
          const verified = Number(row.verified_scored || 0);
          const unverified = Number(row.unverified_settled || 0);
          return (labels[row.checkpoint_type] || row.checkpoint_type)
            + ": " + row.wins + "W / " + row.losses + "L (" + verified + " verified) / "
            + row.passes + " Pass / " + row.pending + " awaiting verified"
            + (unverified ? " / " + unverified + " proxy" : "")
            + " · Acc " + accuracy + " · Brier " + brier;
        }).join(" | ")
      : "No settled checkpoint history yet.";
    const rows = Array.isArray(predictions) ? predictions : [];
    recordsEl.textContent = rows.length
      ? rows.map(row => {
          const remaining = Number(row.seconds_remaining);
          const ageText = Number.isFinite(remaining) ? Math.round(remaining) + "s remaining" : "";
          return (labels[row.checkpoint_type] || row.checkpoint_type) + ": "
            + row.signal + " · " + row.status + " · " + ageText
            + (row.won === true ? " · WON" : row.won === false ? " · LOST" : row.settled ? " · PASS/UNGRADED" : " · PENDING");
        }).join("\\n")
      : "No checkpoint recorded for this contract yet.";
  }
  function renderCheckpointComparison(data) {
    const summaryEl = document.getElementById("checkpoint-comparison-summary");
    const statusEl = document.getElementById("checkpoint-comparison-status");
    const bodyEl = document.getElementById("checkpoint-comparison-body");
    const transitionsEl = document.getElementById("checkpoint-comparison-transitions");
    const core = data?.matched_core_cohort || {};
    const onTime = data?.matched_core_on_time_2m_cohort || {};
    const backup = data?.matched_conditional_backup_cohort || {};
    const accepted = Number(data?.accepted_verified_records || 0);
    const count = (value) => Number.isFinite(Number(value)) ? String(Number(value)) : "0";
    const pct = (value) => value == null || !Number.isFinite(Number(value))
      ? "--" : Number(value).toFixed(1) + "%";
    const metricRows = [
      ["Core matched", "10m Primary", core.metrics?.PRIMARY_10M],
      ["Core matched", "7m Confirmation", core.metrics?.CONFIRM_7M],
      ["Core matched", "2m Settlement", core.metrics?.SETTLEMENT_2M],
      ["On-time 2m matched", "10m Primary", onTime.metrics?.PRIMARY_10M],
      ["On-time 2m matched", "7m Confirmation", onTime.metrics?.CONFIRM_7M],
      ["On-time 2m matched", "2m Settlement", onTime.metrics?.SETTLEMENT_2M],
      ["Conditional 4-checkpoint matched", "5m Backup", backup.metrics?.BACKUP_5M],
      ["Conditional 4-checkpoint matched", "2m Settlement", backup.metrics?.SETTLEMENT_2M]
    ];
    bodyEl.innerHTML = metricRows.map(([cohortLabel, checkpointLabel, metric]) => {
      const row = metric || {};
      return "<tr><td>" + cohortLabel + "</td><td>" + checkpointLabel + "</td>"
        + "<td>" + count(row.contracts) + "</td>"
        + "<td>" + count(row.directional_calls) + "</td>"
        + "<td>" + count(row.wins) + " / " + count(row.losses) + "</td>"
        + "<td>" + pct(row.directional_accuracy_pct) + "</td>"
        + "<td>" + pct(row.directional_coverage_pct) + "</td>"
        + "<td>" + count(row.passes) + "</td></tr>";
    }).join("");
    if (accepted === 0 || data?.status === "NO_VERIFIED_CHECKPOINT_DATA") {
      summaryEl.textContent = "No verified official KXBTC15M checkpoint settlements are available yet. Accuracy remains unavailable; proxy or unverified outcomes are excluded.";
    } else {
      summaryEl.textContent = "Accepted " + accepted + " verified checkpoint records · core matched contracts: "
        + count(core.matched_contracts) + " · strict on-time 2m matched contracts: "
        + count(onTime.matched_contracts) + " · conditional four-checkpoint contracts: "
        + count(backup.matched_contracts);
    }
    statusEl.textContent = "Last successful refresh: " + new Date().toLocaleTimeString()
      + " · sample results remain descriptive until enough verified contracts accumulate.";
    const transitions = data?.paired_direction_transitions || {};
    const onTimeTransitions = data?.on_time_2m_paired_direction_transitions || {};
    const transitionLine = (label, row) => {
      if (!row) return label + ": unavailable";
      return label + ": " + count(row.paired_contracts) + " paired · accuracy "
        + pct(row.earlier_accuracy_on_same_directional_pairs_pct) + " → "
        + pct(row.later_accuracy_on_same_directional_pairs_pct) + " · flips "
        + count(row.direction_flips) + " (corrected " + count(row.flips_corrected_earlier_wrong_to_later_right)
        + " / harmed " + count(row.flips_harmed_earlier_right_to_later_wrong) + ") · later WAIT "
        + count(row.later_waits);
    };
    transitionsEl.textContent = [
      "All matched contracts — " + transitionLine("10m → 2m", transitions["10m_to_2m"]),
      transitionLine("7m → 2m", transitions["7m_to_2m"]),
      transitionLine("Conditional 5m → 2m", transitions["5m_backup_to_2m"]),
      "Strict on-time 2m subset — " + transitionLine("10m → 2m", onTimeTransitions["10m_to_2m"]),
      transitionLine("7m → 2m", onTimeTransitions["7m_to_2m"])
    ].join("\\n");
  }

  let checkpointComparisonInFlight = false;
  async function fetchCheckpointComparison() {
    if (checkpointComparisonInFlight) return;
    checkpointComparisonInFlight = true;
    try {
      const response = await fetch("/api/checkpoints/backtest", {cache:"no-store"});
      if (!response.ok) throw new Error("HTTP " + response.status);
      renderCheckpointComparison(await response.json());
    } catch (error) {
      document.getElementById("checkpoint-comparison-status").textContent =
        "Refresh failed; the last successful comparison is retained. Check the read-only backtest endpoint.";
      const summaryEl = document.getElementById("checkpoint-comparison-summary");
      if (summaryEl.textContent.startsWith("Loading")) {
        summaryEl.textContent = "Verified checkpoint comparison is temporarily unavailable. No live prediction or research record was changed.";
      }
    } finally {
      checkpointComparisonInFlight = false;
    }
  }

  function updateUI(d) {
    if (!d || !d.contract) return;
    lastStateReceivedPerfMs = performance.now();
    const snapshotEpochMs = Date.parse(d.server_time_iso || "");
    lastSnapshotServerEpochMs = Number.isFinite(snapshotEpochMs) ? snapshotEpochMs : null;
    renderCheckpointPanel(d.checkpoint_predictions, d.checkpoint_scoreboard);
    document.getElementById("server-time").textContent = d.server_time_iso;
    contractCloseEpochMs = Number(d.contract.close_timestamp) * 1000;
    contractOpenEpochMs = Number(d.contract.open_timestamp) * 1000;
    document.getElementById("contract-meta").innerHTML = `Contract: <b>${d.contract.ticker}</b> | Kalshi Official: ${d.contract.is_official_kalshi ? "YES" : "NO (UTC Proxy)"} | <a class="api-link" href="/docs" target="_blank">API Docs</a>`;
    tickTimers();
    const engineE = d.engines?.engine_e_final || {};
    const forecastSide = engineE.signal || d.final.directional_signal || d.final.signal || "WAIT";
    const actionability = engineE.actionability || d.final.signal || "WAIT";
    const forecastSource = engineE.forecast_source || "MODEL_DIRECTION";
    const stableSignal = d.final.stability_signal || d.final.directional_signal || d.final.signal;
    const displaySignal = forecastSide !== "WAIT" ? forecastSide : stableSignal;
    const modelConfidence = Number.isFinite(Number(d.final.confidence))
      ? Number(d.final.confidence) : 50;
    const stableUp = d.final.stability_up_probability != null
      && Number.isFinite(Number(d.final.stability_up_probability))
      ? Number(d.final.stability_up_probability) : Number(d.final.up_probability);
    const stableDown = d.final.stability_down_probability != null
      && Number.isFinite(Number(d.final.stability_down_probability))
      ? Number(d.final.stability_down_probability) : Number(d.final.down_probability);
    const fb = document.getElementById("final-badge"); fb.textContent = displaySignal; fb.className = `badge sig-${displaySignal}`;
    document.getElementById("final-conf").textContent = `${modelConfidence.toFixed(1)}%`;
    const upP = (stableUp*100).toFixed(1), dnP = (stableDown*100).toFixed(1);
    document.getElementById("up-prob").textContent = `${upP}%`; document.getElementById("down-prob").textContent = `${dnP}%`;
    document.getElementById("up-bar").style.width = `${upP}%`; document.getElementById("down-bar").style.width = `${dnP}%`;
    const qualifiedSignal = forecastSide;
    document.getElementById("directional-signal").textContent = `${qualifiedSignal} most likely · source: ${forecastSource} · stable: ${stableSignal} · action: ${actionability} · ${d.final.stability_status || "STABILITY_PENDING"}`;
    const selectedProbability = qualifiedSignal === "UP"
      ? Number(engineE.up_probability ?? d.final.up_probability)
      : qualifiedSignal === "DOWN"
        ? Number(engineE.down_probability ?? d.final.down_probability)
        : null;
    const selectedProbabilityText = selectedProbability !== null && Number.isFinite(selectedProbability)
      ? `Most likely settlement side: ${qualifiedSignal} at ${(selectedProbability*100).toFixed(1)}% model probability. `
      : "";
    document.getElementById("final-rationale").textContent = selectedProbabilityText
      + `Trade action: ${actionability}. ` + (d.final.rationale || "Forecast rationale unavailable.");
    document.getElementById("live-price").textContent = fmtUSD(d.evidence.live_price);
    document.getElementById("strike-price").textContent = fmtUSD(d.contract.strike_price);
    document.getElementById("strike-src").textContent = d.contract.strike_source;
    const kalshiFeed = (d.feeds || []).find(f => f.name === "Kalshi KXBTC15M");
    const kalshiQuoteFresh = Boolean(d.contract.is_official_kalshi
      && kalshiFeed?.status === "LIVE"
      && Number.isFinite(Number(kalshiFeed.age_seconds))
      && Number(kalshiFeed.age_seconds) <= 12);
    const yesBid = Number(d.contract.yes_bid_dollars);
    const yesAsk = Number(d.contract.yes_ask_dollars);
    const noBid = Number(d.contract.no_bid_dollars);
    const noAsk = Number(d.contract.no_ask_dollars);
    const hasYesQuotes = d.contract.yes_bid_dollars != null && d.contract.yes_ask_dollars != null
      && Number.isFinite(yesBid) && Number.isFinite(yesAsk)
      && yesBid >= 0 && yesAsk <= 1 && yesBid <= yesAsk;
    const hasNoQuotes = d.contract.no_bid_dollars != null && d.contract.no_ask_dollars != null
      && Number.isFinite(noBid) && Number.isFinite(noAsk)
      && noBid >= 0 && noAsk <= 1 && noBid <= noAsk;
    let kalshiYesMid = null;
    if (kalshiQuoteFresh && hasYesQuotes) kalshiYesMid = (yesBid + yesAsk) / 2;
    else if (kalshiQuoteFresh && hasNoQuotes) kalshiYesMid = 1 - ((noBid + noAsk) / 2);
    document.getElementById("kalshi-yes-quotes").textContent = kalshiQuoteFresh && hasYesQuotes
      ? `${(yesBid*100).toFixed(1)}¢ / ${(yesAsk*100).toFixed(1)}¢`
      : kalshiQuoteFresh && hasNoQuotes
        ? `derived from NO ${(noBid*100).toFixed(1)}¢ / ${(noAsk*100).toFixed(1)}¢`
        : kalshiQuoteFresh ? "NO VALID TWO-SIDED QUOTE" : "STALE / UNAVAILABLE";
    document.getElementById("kalshi-up-prob").textContent = kalshiYesMid === null
      ? "STALE / UNAVAILABLE"
      : `${(kalshiYesMid*100).toFixed(1)}% YES`;
    const forecastUp = Number(d.forecast?.up_probability);
    document.getElementById("kalshi-vs-forecast").textContent = kalshiYesMid === null || !Number.isFinite(forecastUp)
      ? "NOT COMPARABLE"
      : `F ${((forecastUp-kalshiYesMid)*100)>=0?"+":""}${((forecastUp-kalshiYesMid)*100).toFixed(1)} pts vs market`;
    document.getElementById("strike-dist").textContent = `${d.evidence.distance_from_strike>=0?"+":""}${d.evidence.distance_from_strike.toFixed(2)} (${d.evidence.distance_pct.toFixed(3)}%)`;
    const brtiDistance = d.evidence.brti_distance_from_strike;
    document.getElementById("brti-strike-dist").textContent = brtiDistance !== null && brtiDistance !== undefined && Number.isFinite(Number(brtiDistance))
      ? `${Number(brtiDistance)>=0?"+":""}${Number(brtiDistance).toFixed(2)}`
      : "UNAVAILABLE — no substitute";
    document.getElementById("regime-val").textContent = d.regime.regime;
    document.getElementById("agreement-val").textContent = d.final.agreement_status;
    document.getElementById("eng-a").innerHTML = `${sigBadge(d.evidence.signal)} Score ${d.evidence.raw_score} · ${d.engines.engine_a_evidence.status}`;
    document.getElementById("eng-b").textContent = `Weakness ${d.weakness.weakness_score}/100`;
    document.getElementById("dot-b").className = `feed-dot st-${d.engines.engine_b_weakness.status}`;
    document.getElementById("eng-c").textContent = `${d.regime.regime} (>=${d.regime.min_confidence_required}%) · ${d.engines.engine_c_regime.status}`;
    document.getElementById("eng-d").innerHTML = `${sigBadge(d.early.signal)} ${d.early.confidence}% · ${d.engines.engine_d_early.status}`;
    const persistence = d.early_direction_persistence || {};
    const persistenceStatus = persistence.status || "WAIT";
    const persistenceBadge = document.getElementById("persistence-status");
    persistenceBadge.textContent = persistenceStatus;
    persistenceBadge.className = `badge sig-${persistenceStatus === "HOLDING" ? "UP" : persistenceStatus === "REVERSAL_RISK" ? "DOWN" : "WAIT"}`;
    document.getElementById("persistence-original").textContent = persistence.original_signal || "WAIT";
    document.getElementById("persistence-score").textContent = persistence.persistence_score == null
      ? "--" : `${Number(persistence.persistence_score).toFixed(1)} / 100 (support)`;
    document.getElementById("persistence-coverage").textContent = `${(Number(persistence.evidence_coverage || 0)*100).toFixed(0)}%`;
    document.getElementById("persistence-time").textContent =
      `${Number(persistence.seconds_since_first_signal || 0).toFixed(0)}s / ${Number(persistence.seconds_remaining ?? d.contract.seconds_remaining).toFixed(0)}s`;
    document.getElementById("persistence-opposing").textContent = `${Number(persistence.opposing_seconds || 0).toFixed(1)}s`;
    document.getElementById("persistence-rationale").textContent = persistence.rationale || "Waiting for qualified early direction.";
    document.getElementById("eng-e").innerHTML = `${sigBadge(forecastSide)} ${Number(engineE.confidence ?? d.final.confidence).toFixed(1)}% · action ${actionability} · ${d.engines.engine_e_final.status}`;
    const forecast = d.forecast || {};
    const forecastSignal = forecast.signal || "WAIT";
    const forecastModelSignal = forecast.model_signal || "WAIT";
    document.getElementById("eng-f").innerHTML = `${sigBadge(forecastModelSignal)} ${Number(forecast.confidence || 0).toFixed(1)}% · ${d.engines.engine_f_forecast?.status || "UNKNOWN"}`;
    const forecastBadge = document.getElementById("forecast-badge");
    forecastBadge.textContent = forecastSignal;
    forecastBadge.className = `badge sig-${forecastSignal}`;
    document.getElementById("forecast-model-vote").textContent = `${forecastModelSignal} · ${forecast.research_mode || "UNAVAILABLE"}`;
    document.getElementById("forecast-research-status").textContent = forecast.research_eligible === true
      ? "QUALIFIED — INDEPENDENT RESEARCH LOCK"
      : "NOT QUALIFIED — INSUFFICIENT / DEGRADED EVIDENCE";
    document.getElementById("forecast-conf").textContent = `${Number(forecast.confidence || 0).toFixed(1)}%`;
    const liveForecastConfidence = Math.max(0, Math.min(100, Number(forecast.confidence || 0)));
    document.getElementById("forecast-confidence-label").textContent = `${liveForecastConfidence.toFixed(1)}%`;
    document.getElementById("forecast-confidence-bar").style.width = `${liveForecastConfidence}%`;
    document.getElementById("forecast-locked-confidence").textContent = forecast.locked
      ? `${Number(forecast.locked_confidence ?? forecast.confidence).toFixed(1)}% · ${forecast.locked_signal || ""}`
      : "Not captured — live confidence shown above";
    document.getElementById("forecast-up").textContent = `${(Number(forecast.up_probability ?? 0.5)*100).toFixed(1)}%`;
    document.getElementById("forecast-down").textContent = `${(Number(forecast.down_probability ?? 0.5)*100).toFixed(1)}%`;
    document.getElementById("forecast-calibration").textContent = `${Number(forecast.calibration_samples || 0)} / 30 settled locks`;
    document.getElementById("forecast-rationale").textContent = forecast.rationale || "Forecast warming up.";
    document.getElementById("forecast-lock-status").textContent = forecast.locked
      ? `LOCKED ${forecast.locked_signal || ""} · ${forecast.locked_at_iso || ""}`
      : "NOT LOCKED";
    forecastLockReady = Boolean(d.contract.is_official_kalshi
      && d.engines.engine_f_forecast?.input_health?.research_fresh
      && forecast.research_eligible === true
      && ["UP","DOWN"].includes(forecastModelSignal)
      && Number(d.contract.seconds_remaining) > 120
      && !forecast.locked);
    document.getElementById("forecast-lock-button").disabled = !forecastLockReady || forecastLockPending;
    document.getElementById("forecast-lock-button").textContent = forecast.locked ? "Forecast Locked" : "Lock Engine F Forecast";
    document.getElementById("engine-notes").textContent = d.final.agreement_details.join(" • ");
    document.getElementById("buy-pct").textContent = `${d.evidence.buying_pressure_pct}%`; document.getElementById("sell-pct").textContent = `${d.evidence.selling_pressure_pct}%`;
    document.getElementById("buy-bar").style.width = `${d.evidence.buying_pressure_pct}%`; document.getElementById("sell-bar").style.width = `${d.evidence.selling_pressure_pct}%`;
    document.getElementById("flow-sample").textContent = `${d.evidence.trade_count_60s} trades · ${Number(d.evidence.trade_volume_60s || 0).toFixed(4)} BTC · ${Math.round(Number(d.evidence.flow_sample_quality || 0)*100)}% quality`;
    document.getElementById("flow-integrity").textContent = d.evidence.trade_flow_history_complete === true
      ? "VERIFIED CONTIGUOUS BINANCE WINDOW"
      : "PARTIAL / UNVERIFIED — REDUCED DIRECTIONAL WEIGHT";
    document.getElementById("delta-cvd").textContent = `${d.evidence.trade_delta_60s>=0?"+":""}${d.evidence.trade_delta_60s} / ${d.evidence.cvd_contract>=0?"+":""}${d.evidence.cvd_contract} BTC`;
    document.getElementById("cvd-bias-score").textContent = d.evidence.cvd_contract_complete === true
      ? Number(d.evidence.cvd_bias_score || 0).toFixed(3)
      : "0.000 — partial CVD not weighted";
    document.getElementById("cvd-history-status").textContent = d.evidence.cvd_contract_complete === true
      ? "COMPLETE"
      : "PARTIAL — NOT FULL CONTRACT HISTORY";
    document.getElementById("obi-val").textContent = d.evidence.orderbook_imbalance.toFixed(3);
    document.getElementById("large-order-bias").textContent = Number(d.evidence.large_order_bias || 0).toFixed(3);
    document.getElementById("structure-bias").textContent = d.evidence.structure_bias || "INSUFFICIENT_HISTORY";
    const absorptionBias = Number(d.weakness.absorption_bias_score || 0);
    document.getElementById("absorption-response").textContent = d.weakness.absorption_detected
      ? (absorptionBias > 0 ? "BULLISH — SELLERS ABSORBED" : absorptionBias < 0 ? "BEARISH — BUYERS ABSORBED" : "PRESSURE DIVERGENCE")
      : "NONE / INSUFFICIENT EVIDENCE";
    const ar = d.absorption_reversal || {};
    const arStatus = document.getElementById("ar-status");
    arStatus.textContent = ar.status || "WARMING";
    arStatus.className = "badge " + (ar.reversal_confirmed ? "sig-" + (ar.reversal_signal || "WAIT") : "sig-WAIT");
    document.getElementById("ar-classification").textContent = ar.classification || "INSUFFICIENT HISTORY";
    const arBias = ar.directional_bias || "WAIT";
    const arBiasEl = document.getElementById("ar-bias");
    arBiasEl.textContent = arBias;
    arBiasEl.className = arBias === "UP" || arBias === "DOWN" ? "badge sig-" + arBias : "";
    document.getElementById("ar-strength").textContent = `${Number(ar.strength || 0).toFixed(1)} / ${Number(ar.confidence || 0).toFixed(1)}`;
    document.getElementById("ar-flow").textContent = `${Number(ar.buy_volume_15s || 0).toFixed(4)} / ${Number(ar.sell_volume_15s || 0).toFixed(4)} BTC`;
    document.getElementById("ar-quality").textContent = `${Number(ar.trade_count_15s || 0)} trades / ${(Number(ar.flow_dominance || 0) * 100).toFixed(1)}%`;
    const priceFmt = (v) => v == null || !Number.isFinite(Number(v)) ? "--" : `${Number(v) > 0 ? "+" : ""}${Number(v).toFixed(2)} bps`;
    document.getElementById("ar-price-response").textContent = `${priceFmt(ar.prior_price_return_bps)} / ${priceFmt(ar.price_return_bps)}`;
    document.getElementById("ar-aligned-response").textContent = priceFmt(ar.aligned_response_bps);
    document.getElementById("ar-confirmation").textContent = ar.reversal_confirmed
      ? `CONFIRMED — ${ar.reversal_signal}`
      : ar.reversal_watch ? "WATCH — waiting for price confirmation" : "NOT CONFIRMED";
    document.getElementById("ar-rationale").textContent = ar.rationale || "Waiting for market observations.";
    const leadership = d.radar_leadership || {};
    document.getElementById("radar-aggressor").textContent = leadership.dominant_aggressor || "WAIT";
    const developing = leadership.provisional_leader || "WAIT";
    const developingEl = document.getElementById("radar-developing-leader");
    developingEl.textContent = developing;
    developingEl.className = developing === "UP" || developing === "DOWN" ? "badge sig-" + developing : "badge sig-WAIT";
    document.getElementById("radar-leadership-state").textContent = (leadership.raw_leadership_state || leadership.leadership_state || "NO_CLEAR_LEADER").replaceAll("_", " ") + " · " + Math.round(Number(leadership.provisional_quality || 0) * 100) + "%";
    const leaderCandidate = leadership.provisional_candidate || "WAIT";
    const leaderAge = Number(leadership.provisional_candidate_seconds || 0).toFixed(1);
    document.getElementById("radar-leader-stability").textContent =
      (leadership.provisional_stability_state || leadership.leadership_state || "NO_CLEAR_LEADER").replaceAll("_", " ")
      + (leaderCandidate !== "WAIT" ? " · candidate " + leaderCandidate + " " + leaderAge + "s" : "");
    const controlCandidate = leadership.control_candidate || "WAIT";
    const controlAge = Number(leadership.control_candidate_seconds || 0).toFixed(1);
    document.getElementById("radar-control-stability").textContent =
      (leadership.control_stability_state || "WAIT_MARGIN_OR_CONFLICT").replaceAll("_", " ")
      + (controlCandidate !== "WAIT" ? " · candidate " + controlCandidate + " " + controlAge + "s" : "");
    const rawMargin = Number(leadership.raw_control_margin);
    document.getElementById("radar-raw-control-margin").textContent =
      Number.isFinite(rawMargin) ? (rawMargin > 0 ? "+" : "") + rawMargin.toFixed(1) : "--";
    const control = leadership.effective_control || "WAIT";
    const controlReady = leadership.status === "READY" && (control === "UP" || control === "DOWN");
    const developingOnly = !controlReady && (developing === "UP" || developing === "DOWN");
    const controlEl = document.getElementById("radar-control");
    controlEl.textContent = control + " · " + (leadership.status || "WARMING");
    controlEl.className = control === "UP" || control === "DOWN" ? "badge sig-" + control : "badge sig-WAIT";
    document.getElementById("radar-control-scores").textContent =
      Number(leadership.up_control_score || 0).toFixed(1) + " / " + Number(leadership.down_control_score || 0).toFixed(1);
    document.getElementById("radar-control-quality").textContent =
      (Number(leadership.control_margin || 0) > 0 ? "+" : "") + Number(leadership.control_margin || 0).toFixed(1)
      + " / " + Math.round(Number(leadership.evidence_quality || 0) * 100) + "%";
    const kalshiYes = leadership.kalshi_yes_probability;
    document.getElementById("radar-kalshi-prob").textContent =
      kalshiYes == null ? "--" : (Number(kalshiYes) * 100).toFixed(1) + "% YES / UP";
    const kalshiSignal = leadership.kalshi_market_signal || "WAIT";
    const kalshiStatus = leadership.kalshi_market_status || "UNAVAILABLE";
    const kalshiSpread = leadership.kalshi_quote_spread;
    const kalshiReadEl = document.getElementById("radar-kalshi-read");
    kalshiReadEl.textContent = kalshiSignal + " · " + kalshiStatus
      + (kalshiSpread == null ? "" : " · " + (Number(kalshiSpread) * 100).toFixed(1) + "¢ spread");
    kalshiReadEl.className = kalshiSignal === "UP" || kalshiSignal === "DOWN"
      ? "badge sig-" + kalshiSignal : "badge sig-WAIT";
    const crossSignal = leadership.cross_venue_signal || "WAIT";
    const crossStatus = leadership.cross_venue_status || "UNAVAILABLE";
    const crossCount = Number(leadership.cross_venue_venue_count || 0);
    const crossAgreement = Number(leadership.cross_venue_agreement_ratio || 0);
    const crossEl = document.getElementById("radar-cross-venue");
    crossEl.textContent = crossSignal + " · " + crossStatus
      + (crossCount ? " · " + crossCount + " venues" : "");
    crossEl.className = crossSignal === "UP" || crossSignal === "DOWN"
      ? "badge sig-" + crossSignal : "badge sig-WAIT";
    const crossMedian = leadership.cross_venue_median_delta_ratio;
    const crossSources = Array.isArray(leadership.cross_venue_sources)
      ? leadership.cross_venue_sources.join("/")
      : "";
    document.getElementById("radar-cross-venue-quality").textContent =
      crossCount + " / " + (crossAgreement * 100).toFixed(1) + "%"
      + (crossMedian == null ? "" : " · median " + (Number(crossMedian) * 100).toFixed(1) + "%")
      + (crossSources ? " · " + crossSources : "");
    document.getElementById("radar-control-rationale").textContent =
      leadership.rationale || "Waiting for early trade/price evidence; confirmed control remains separate.";
    // Diagnostic-only evidence-family display. Never feeds a signal or decision.
    const familyLabels = {
      aggressive_flow: "Aggressive flow",
      price_response: "Price response",
      passive_liquidity: "Passive liquidity"
    };
    const familyContainer = document.getElementById("radar-family-breakdown");
    const familyNumberIsFinite = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));
    const families = leadership.evidence_families && typeof leadership.evidence_families === "object"
      ? leadership.evidence_families : {};
    const familyRows = Object.entries(familyLabels).map(([key, label]) => {
      const family = families[key];
      if (!family || family.status !== "READY" || !familyNumberIsFinite(family.score)) {
        return {label, value:"UNAVAILABLE — insufficient evidence", signal:"WAIT"};
      }
      const score = Number(family.score);
      const signal = family.signal || (score > 0 ? "UP" : score < 0 ? "DOWN" : "WAIT");
      const contribution = familyNumberIsFinite(family.contribution)
        ? (Number(family.contribution) > 0 ? "+" : "") + Number(family.contribution).toFixed(1) + " pts"
        : "--";
      const components = Array.isArray(family.components) ? family.components.join(" + ") : "";
      return {label, signal, value: signal + " · " + contribution + (components ? " · " + components : "")};
    });
    familyContainer.replaceChildren(...familyRows.map(row => {
      const line = document.createElement("div");
      line.className = "kv";
      const label = document.createElement("span");
      label.textContent = row.label;
      const value = document.createElement("span");
      value.textContent = row.value;
      value.className = row.signal === "UP" || row.signal === "DOWN" ? "badge sig-" + row.signal : "badge sig-WAIT";
      line.append(label, value);
      return line;
    }));
    const absorptionAdjustment = Number(leadership.absorption_adjustment);
    document.getElementById("radar-absorption-adjustment").textContent =
      Number.isFinite(absorptionAdjustment)
        ? (absorptionAdjustment > 0 ? "+" : "") + absorptionAdjustment.toFixed(1) + " pts"
        : "--";
    document.getElementById("radar-control-persistence-summary").textContent =
      (leadership.control_stability_state || "WAIT_MARGIN_OR_CONFLICT").replaceAll("_", " ")
      + (controlCandidate !== "WAIT" ? " · " + controlCandidate + " candidate for " + controlAge + "s" : "")
      + (controlReady ? " · confirmed control" : developingOnly ? " · developing only" : " · no confirmed control");
    // Display-only explanation; it does not calculate or alter any signal.
    const finiteNumber = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));
    const sideOfStrike = (value) => !finiteNumber(value) ? "UNAVAILABLE"
      : Number(value) > 0 ? "ABOVE STRIKE" : Number(value) < 0 ? "BELOW STRIKE" : "AT STRIKE";
    const spotDistance = d.evidence?.distance_from_strike;
    document.getElementById("radar-price-position").textContent =
      finiteNumber(spotDistance) ? sideOfStrike(spotDistance) + " · " + (Number(spotDistance) > 0 ? "+" : "") + Number(spotDistance).toFixed(2) : "UNAVAILABLE";
    document.getElementById("radar-brti-position").textContent =
      finiteNumber(brtiDistance) ? sideOfStrike(brtiDistance) + " · " + (Number(brtiDistance) > 0 ? "+" : "") + Number(brtiDistance).toFixed(2) : "UNAVAILABLE — no substitute";
    const buyPct = finiteNumber(d.evidence?.buying_pressure_pct) ? Number(d.evidence.buying_pressure_pct) : NaN;
    const sellPct = finiteNumber(d.evidence?.selling_pressure_pct) ? Number(d.evidence.selling_pressure_pct) : NaN;
    const delta60 = d.evidence?.trade_delta_60s;
    document.getElementById("radar-flow-evidence").textContent =
      (leadership.dominant_aggressor || "WAIT") + " · buy/sell "
      + (Number.isFinite(buyPct) ? buyPct.toFixed(1) : "--") + "/"
      + (Number.isFinite(sellPct) ? sellPct.toFixed(1) : "--") + "%"
      + " · delta " + (finiteNumber(delta60) ? (Number(delta60) > 0 ? "+" : "") + Number(delta60).toFixed(4) : "--")
      + " BTC · CVD " + (d.evidence?.cvd_contract_complete === true ? "COMPLETE" : "PARTIAL — NOT FULLY WEIGHTED");
    const alignedResponse = ar.aligned_response_bps;
    const reversalText = ar.reversal_confirmed
      ? "REVERSAL CONFIRMED " + (ar.reversal_signal || "")
      : ar.reversal_watch ? "REVERSAL WATCH — NOT CONFIRMED" : "NO CONFIRMED REVERSAL";
    document.getElementById("radar-price-response-evidence").textContent =
      (finiteNumber(alignedResponse) ? (Number(alignedResponse) > 0 ? "+" : "") + Number(alignedResponse).toFixed(2) + " bps aligned response" : "PRICE RESPONSE UNAVAILABLE")
      + " · " + reversalText;
    const venueSignal = leadership.cross_venue_signal || "WAIT";
    const venueStatus = leadership.cross_venue_status || "UNAVAILABLE";
    const venueAgreement = finiteNumber(leadership.cross_venue_agreement_ratio) ? Number(leadership.cross_venue_agreement_ratio) : 0;
    document.getElementById("radar-venue-evidence").textContent =
      venueSignal + " · " + venueStatus + " · " + Number(leadership.cross_venue_venue_count || 0)
      + " fresh venues · " + (venueAgreement * 100).toFixed(1) + "% agreement";
    const whoEl = document.getElementById("radar-who-winning");
    whoEl.textContent = controlReady ? "CONFIRMED CONTROL: " + control
      : developingOnly ? "DEVELOPING LEADER: " + developing + " · NOT CONFIRMED" : "NO CLEAR LEADER";
    whoEl.className = "badge sig-" + (controlReady ? control : "WAIT");
    const flowConflict = (buyPct > sellPct && finiteNumber(spotDistance) && Number(spotDistance) < 0)
      || (sellPct > buyPct && finiteNumber(spotDistance) && Number(spotDistance) > 0);
    const explanation = [];
    explanation.push("Spot is " + sideOfStrike(spotDistance).toLowerCase()
      + "; official BRTI is " + sideOfStrike(brtiDistance).toLowerCase() + ".");
    explanation.push("Aggressor read is " + (leadership.dominant_aggressor || "WAIT")
      + (flowConflict ? ", but spot position conflicts with pressure." : "."));
    explanation.push(reversalText + ".");
    explanation.push(controlReady ? "Confirmed control is " + control + " under existing stability and quality checks."
      : developingOnly ? developing + " is only a developing leader; control safeguards have not confirmed it."
      : "Existing safeguards are withholding confirmed control.");
    document.getElementById("radar-why-summary").textContent = explanation.join(" ");
    // Display-only market control summary built from existing independent readings.
    const marketStructure = d.structure_hold || {};
    const brtiSide = finiteNumber(brtiDistance) ? (Number(brtiDistance) > 0 ? "UP · ABOVE" : Number(brtiDistance) < 0 ? "DOWN · BELOW" : "AT STRIKE") : "UNAVAILABLE";
    document.getElementById("mc-brti").textContent = brtiSide + (finiteNumber(brtiDistance) ? " · " + (Number(brtiDistance) > 0 ? "+" : "") + Number(brtiDistance).toFixed(2) : "");
    const marketFlow = leadership.dominant_aggressor || "WAIT";
    document.getElementById("mc-flow").textContent = marketFlow + " · buy/sell " + (Number.isFinite(buyPct) ? buyPct.toFixed(1) : "--") + "/" + (Number.isFinite(sellPct) ? sellPct.toFixed(1) : "--") + "% · delta " + (finiteNumber(delta60) ? (Number(delta60) > 0 ? "+" : "") + Number(delta60).toFixed(4) : "--") + " BTC";
    document.getElementById("mc-venues").textContent = (leadership.cross_venue_signal || "WAIT") + " · " + (leadership.cross_venue_status || "UNAVAILABLE") + " · " + Number(leadership.cross_venue_venue_count || 0) + " venues · " + (Number(leadership.cross_venue_agreement_ratio || 0) * 100).toFixed(1) + "% agreement";
    document.getElementById("mc-structure").textContent = (marketStructure.signal || "WAIT") + " · " + (marketStructure.state || "UNCERTAIN") + " · quality " + (Number(marketStructure.quality || 0) * 100).toFixed(0) + "%";
    const marketControlReady = leadership.status === "READY" && (control === "UP" || control === "DOWN");
    const marketDeveloping = !marketControlReady && (developing === "UP" || developing === "DOWN");
    const marketLeader = marketControlReady ? "CONFIRMED " + control : marketDeveloping ? "DEVELOPING " + developing + " · NOT CONFIRMED" : "NO CLEAR LEADER";
    const marketLeaderEl = document.getElementById("mc-leader");
    marketLeaderEl.textContent = marketLeader;
    marketLeaderEl.className = marketControlReady ? "badge sig-" + control : "badge sig-WAIT";
    const marketWinRadar = d.settlement_win_radar || {};
    document.getElementById("mc-settlement").textContent = (marketWinRadar.signal || "WAIT") + " · " + (marketWinRadar.status || "UNAVAILABLE")
      + (finiteNumber(marketWinRadar.up_probability) && finiteNumber(marketWinRadar.down_probability) ? " · UP " + (Number(marketWinRadar.up_probability) * 100).toFixed(1) + "% / DOWN " + (Number(marketWinRadar.down_probability) * 100).toFixed(1) + "%" : "");
    const marketAction = d.final?.signal || "WAIT";
    document.getElementById("mc-action").textContent = marketAction + (marketAction === "WAIT" ? " · NO TRADE PERMISSION" : " · ACTIONABLE UNDER EXISTING SAFEGUARDS");
    const marketBlockers = [];
    if (marketAction === "WAIT") marketBlockers.push("Engine E actionability is WAIT");
    if (leadership.status !== "READY") marketBlockers.push("market control not confirmed (" + (leadership.status || "UNKNOWN") + ")");
    if (marketWinRadar.status && marketWinRadar.status !== "READY") marketBlockers.push("settlement radar " + marketWinRadar.status);
    if (marketStructure.state === "UNCERTAIN" || marketStructure.status === "BUILDING_HISTORY") marketBlockers.push("structure not confirmed");
    if (!marketBlockers.length) marketBlockers.push("No displayed blocker; retain all existing safeguards");
    document.getElementById("mc-blocker").textContent = marketBlockers.join(" · ");
    document.getElementById("mc-status").textContent = marketControlReady ? "CONTROL CONFIRMED" : marketDeveloping ? "DEVELOPING ONLY" : "NO CLEAR LEADER";
    document.getElementById("mc-status").className = "badge sig-" + (marketControlReady ? control : "WAIT");
    document.getElementById("mc-explanation").textContent = "Evidence direction: " + (d.evidence?.signal || "WAIT") + " · BRTI position: " + brtiSide + " · aggressor: " + marketFlow + " · venue consensus: " + (leadership.cross_venue_signal || "WAIT") + " · structure: " + (marketStructure.signal || "WAIT") + ". Separate readings, not a combined probability.";
    const qualifiedUp = engineE.up_probability;
    const qualifiedDown = engineE.down_probability;
    document.getElementById("qualified-probabilities").textContent = finiteNumber(qualifiedUp) && finiteNumber(qualifiedDown)
      ? "UP " + (Number(qualifiedUp) * 100).toFixed(1) + "% / DOWN " + (Number(qualifiedDown) * 100).toFixed(1) + "% · Engine E"
      : "UNAVAILABLE";
    const winRadar = d.settlement_win_radar || {};
    const winStatus = winRadar.status || "WARMING";
    const winSignal = winRadar.signal || "WAIT";
    const winStatusEl = document.getElementById("win-radar-status");
    winStatusEl.textContent = winStatus;
    winStatusEl.className = "badge sig-" + (winSignal === "UP" || winSignal === "DOWN" ? winSignal : "WAIT");
    const winSignalEl = document.getElementById("win-radar-signal");
    winSignalEl.textContent = winSignal;
    winSignalEl.className = "badge sig-" + (winSignal === "UP" || winSignal === "DOWN" ? winSignal : "WAIT");
    document.getElementById("win-radar-up").textContent = (Number(winRadar.up_probability ?? 0.5) * 100).toFixed(1) + "%";
    document.getElementById("win-radar-down").textContent = (Number(winRadar.down_probability ?? 0.5) * 100).toFixed(1) + "%";
    const winNum = (v, digits=2) => v == null || !Number.isFinite(Number(v)) ? "--" : Number(v).toFixed(digits);
    document.getElementById("win-radar-prices").textContent = winNum(winRadar.brti_price) + " / " + winNum(winRadar.strike_price);
    document.getElementById("win-radar-risk").textContent =
      (winRadar.distance_from_strike == null ? "--" : (Number(winRadar.distance_from_strike) >= 0 ? "+" : "") + winNum(winRadar.distance_from_strike))
      + " / " + winNum(winRadar.expected_remaining_move);
    document.getElementById("win-radar-cushion").textContent =
      winRadar.settlement_cushion_ratio == null ? "UNAVAILABLE" : winNum(winRadar.settlement_cushion_ratio, 2) + "x / " + (winRadar.lead_strength || "UNAVAILABLE");
    document.getElementById("win-radar-trend").textContent =
      winNum(winRadar.trend_15s_bps, 3) + " / " + winNum(winRadar.trend_60s_bps, 3) + " bps";
    document.getElementById("win-radar-rationale").textContent =
      winRadar.rationale || "Waiting for official BRTI observations.";
    const structure = d.structure_hold || {};
    const structureState = structure.state || "UNCERTAIN";
    const structureSignal = structure.signal || "WAIT";
    const structureStateEl = document.getElementById("structure-hold-state");
    structureStateEl.textContent = structureState;
    structureStateEl.className = "badge sig-" + (structureSignal === "UP" || structureSignal === "DOWN" ? structureSignal : "WAIT");
    const structureSignalEl = document.getElementById("structure-hold-signal");
    structureSignalEl.textContent = structureSignal;
    structureSignalEl.className = "badge sig-" + (structureSignal === "UP" || structureSignal === "DOWN" ? structureSignal : "WAIT");
    document.getElementById("structure-hold-score").textContent =
      Number(structure.score || 0).toFixed(2) + " / " + Math.round(Number(structure.quality || 0) * 100) + "%";
    document.getElementById("structure-hold-hhhl").textContent =
      (structure.higher_high ? "YES" : "NO") + " / " + (structure.higher_low ? "YES" : "NO");
    document.getElementById("structure-hold-lhll").textContent =
      (structure.lower_high ? "YES" : "NO") + " / " + (structure.lower_low ? "YES" : "NO");
    document.getElementById("structure-hold-break").textContent =
      structure.break_down_confirmed ? "DOWN — HIGH FAILING" : structure.break_up_confirmed ? "UP — LOW FAILING" : "NONE";
    document.getElementById("structure-hold-trend").textContent =
      winNum(structure.trend_15s_bps, 3) + " / " + winNum(structure.trend_60s_bps, 3) + " bps";
    document.getElementById("structure-hold-rationale").textContent =
      structure.rationale || "Waiting for enough fresh official BRTI structure history.";
    document.getElementById("mom-rsi").textContent = `${d.evidence.momentum_score} / RSI ${d.evidence.rsi_history_sufficient && d.evidence.rsi_14 != null ? Number(d.evidence.rsi_14).toFixed(1) : "N/A — history building"}`;
    document.getElementById("vol-val").textContent = d.evidence.volatility_history_sufficient
      ? `${(d.evidence.volatility_annualized*100).toFixed(1)}%`
      : "N/A — history building";
    document.getElementById("sb-mode").textContent = d.scoreboard.trading_mode.toUpperCase();
    const pnlSign = d.scoreboard.realized_pnl_usd >= 0 ? "+" : "";
    document.getElementById("sb-pnl").textContent = `${fmtUSD(d.scoreboard.bankroll_usd)} (${pnlSign}${fmtUSD(d.scoreboard.realized_pnl_usd)})`;
    document.getElementById("sb-total").textContent = `${d.scoreboard.total_predictions} / ${d.scoreboard.pending_predictions}`;
    document.getElementById("sb-final").textContent = `${d.scoreboard.final_wins} / ${d.scoreboard.final_losses} / ${d.scoreboard.final_accuracy_pct}% (${d.scoreboard.final_scored} scored)`;
    document.getElementById("sb-main").textContent = `${d.scoreboard.main_wins} / ${d.scoreboard.main_losses} / ${d.scoreboard.main_accuracy_pct}% (${d.scoreboard.main_scored} scored)`;
    document.getElementById("sb-early").textContent = `${d.scoreboard.early_wins} / ${d.scoreboard.early_losses} / ${d.scoreboard.early_accuracy_pct}% (${d.scoreboard.early_scored} scored)`;
    document.getElementById("sb-early-checkpoint").textContent = `${d.scoreboard.early_checkpoint_wins} / ${d.scoreboard.early_checkpoint_losses} / ${d.scoreboard.early_checkpoint_accuracy_pct}% (${d.scoreboard.early_checkpoint_scored} scored)`;
    document.getElementById("sb-forecast").textContent = `${d.scoreboard.forecast_wins} / ${d.scoreboard.forecast_losses} / ${d.scoreboard.forecast_accuracy_pct}% (${d.scoreboard.forecast_scored} scored)`;
    document.getElementById("sb-forecast-brti").textContent = `${d.scoreboard.forecast_brti_wins} / ${d.scoreboard.forecast_brti_losses} / ${d.scoreboard.forecast_brti_accuracy_pct}% (${d.scoreboard.forecast_brti_scored} scored)`;
    document.getElementById("sb-forecast-tape").textContent = `${d.scoreboard.forecast_tape_wins} / ${d.scoreboard.forecast_tape_losses} / ${d.scoreboard.forecast_tape_accuracy_pct}% (${d.scoreboard.forecast_tape_scored} scored)`;
    document.getElementById("sb-kalshi-market").textContent = `${d.scoreboard.kalshi_market_wins} / ${d.scoreboard.kalshi_market_losses} / ${d.scoreboard.kalshi_market_accuracy_pct}% (${d.scoreboard.kalshi_market_scored} matched)`;
    document.getElementById("sb-brier").textContent = d.scoreboard.brier_score != null ? d.scoreboard.brier_score.toFixed(4) : "Awaiting settlements";
    document.getElementById("sb-waits").textContent = d.scoreboard.waits_issued;
    renderFeedStatuses(d.feeds);
    document.getElementById("trades-body").innerHTML = (d.recent_trades||[]).map(t => `<tr><td>${t.timestamp_iso.split(" ")[1]}</td><td>${t.mode.toUpperCase()}</td><td>${t.contract_ticker}</td><td>${t.side}</td><td>${t.contracts}</td><td>$${t.entry_price.toFixed(2)}</td><td>${t.quote_source}</td><td>$${t.fee_paid.toFixed(2)}</td><td>+${(t.net_edge*100).toFixed(1)}c</td><td>${t.status}</td><td style="color:${t.pnl_usd>=0?'var(--up)':'var(--down)'};font-weight:700;">${t.pnl_usd>=0?'+':''}$${t.pnl_usd.toFixed(2)}</td></tr>`).join("");
    document.getElementById("history-body").innerHTML = (d.recent_predictions||[]).map(p => {
      let resText = "PENDING";
      if (p.settled) resText = p.final_won===true ? `<span style="color:var(--up);font-weight:700;">WIN</span>` : (p.final_won===false ? `<span style="color:var(--down);font-weight:700;">LOSS</span>` : `<span style="color:var(--wait);">WAIT (not scored)</span>`);
      return `<tr><td>${p.timestamp_iso.split(" ")[1]}</td><td><span class="badge">LOCKED</span></td><td>${p.contract_ticker}</td><td>${fmtUSD(p.strike_price)}</td><td>${fmtUSD(p.btc_price_at_pred)}</td><td>${Math.round(p.seconds_remaining)}s</td><td>${sigBadge(p.main_signal)}</td><td>${sigBadge(p.early_signal)}</td><td>${sigBadge(p.final_signal)}</td><td>${p.confidence.toFixed(1)}%</td><td>${p.actual_outcome||"--"}</td><td>${p.settlement_source||"--"}</td><td>${resText}</td></tr>`;
    }).join("");
  }
  async function lockEngineFForecast() {
    const button = document.getElementById("forecast-lock-button");
    const note = document.getElementById("forecast-lock-note");
    if (forecastLockPending || button.disabled) return;
    forecastLockPending = true;
    button.disabled = true;
    note.textContent = "Locking current Engine F forecast...";
    try {
      const response = await fetch("/api/forecast/lock", {
        method:"POST",
        headers:{"Content-Type":"application/json"}
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Forecast lock was rejected");
      forecastLockReady = false;
      note.textContent = "Forecast locked for this official contract. This is separate from Engine E and does not place a trade.";
      await fetchInitial();
    } catch (error) {
      note.textContent = error.message || "Could not lock forecast.";
    } finally {
      forecastLockPending = false;
      button.disabled = !forecastLockReady;
    }
  }
  document.getElementById("forecast-lock-button").addEventListener("click", lockEngineFForecast);
  async function fetchMultiExchange() {
    try {
      const res = await fetch("/api/multi-exchange");
      if (!res.ok) return;
      const m = await res.json();
      const statusEl = document.getElementById("mx-status");
      statusEl.textContent = "SYNTHETIC / " + m.status;
      statusEl.style.color = m.status === "LIVE" && m.quality?.eligible ? "var(--up)" : "var(--wait)";
      const quality = m.quality || {};
      document.getElementById("mx-quality").textContent =
        quality.eligible ? `PASS · ${quality.accepted_venue_count} venues · ${Number(m.reference_age_seconds||0).toFixed(1)}s · supplemental evidence active`
          : `BLOCKED · ${quality.reason || "quality gate not met"} · not used by prediction`;
      document.getElementById("mx-price").textContent = m.reference_price != null ? fmtUSD(m.reference_price) : "Waiting for 2 USD venues";
      document.getElementById("mx-venues").textContent = `${(m.included_venues||[]).join(", ")||"--"} (${m.usd_venue_count_live||0}/2 USD feeds)`;
      document.getElementById("mx-venue-health").textContent = (m.venues||[]).map(v => `${v.venue}: ${v.status}${v.connected ? " [connected]" : ""}${v.age_seconds!=null ? " "+Number(v.age_seconds).toFixed(1)+"s" : ""}`).join(" | ") || "--";
      document.getElementById("mx-bid-depth").textContent = fmtUSD(m.consolidated_bid_depth_usd_within_25bps||0);
      document.getElementById("mx-ask-depth").textContent = fmtUSD(m.consolidated_ask_depth_usd_within_25bps||0);
      document.getElementById("mx-imbalance").textContent = m.consolidated_imbalance == null ? "--" : (m.consolidated_imbalance*100).toFixed(2)+"%";
      const flow15 = m.trade_flow?.windows?.["15"];
      const flow60 = m.trade_flow?.windows?.["60"];
      const deltaFmt = (f) => !f ? "--" : (f.status!=="ACTIVE" ? f.status : ((f.delta_btc>0?"+":"")+Number(f.delta_btc).toFixed(4)+" BTC"));
      document.getElementById("mx-flow-delta").textContent = deltaFmt(flow15)+" / "+deltaFmt(flow60)+(flow60?.status==="ACTIVE"&&flow60.delta_ratio!=null?" ("+(flow60.delta_ratio*100).toFixed(1)+"%)":"");
      document.getElementById("mx-flow-volume").textContent = flow60?.status==="ACTIVE" ? Number(flow60.buy_volume_btc||0).toFixed(4)+" / "+Number(flow60.sell_volume_btc||0).toFixed(4) : (flow60?.status||"--");
      document.getElementById("mx-flow-sources").textContent = flow60?.source_venues?.join(", ") || "--";
      document.getElementById("mx-primary-diff").textContent = m.reference_vs_primary_bps == null ? "--" : (m.reference_vs_primary_bps>0?"+":"")+m.reference_vs_primary_bps.toFixed(2)+" bps";
      document.getElementById("mx-brti-diff").textContent = m.reference_vs_brti_bps == null ? "--" : (m.reference_vs_brti_bps>0?"+":"")+m.reference_vs_brti_bps.toFixed(2)+" bps";
      document.getElementById("mx-strike-diff").textContent = m.reference_vs_strike_bps == null ? "--" : (m.reference_vs_strike_bps>0?"+":"")+m.reference_vs_strike_bps.toFixed(2)+" bps";
      document.getElementById("mx-method").textContent = m.method;
    } catch(e) {}
  }
  function renderFeedStatuses(feeds) {
    if (!Array.isArray(feeds)) return;
    const escapeFeedText = (value) => String(value ?? "").replace(/[&<>"']/g, ch => ({
      "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
    })[ch]);
    document.getElementById("feeds-list").innerHTML = feeds.map(f => {
      const d = f.diagnostics || {};
      const kalshiLine = f.name === "Kalshi KXBTC15M"
        ? `<small class="muted">quote snapshot ${d.quote_snapshot_age_seconds == null ? "never" : Number(d.quote_snapshot_age_seconds).toFixed(1)+"s"} · contract refresh ${d.contract_refresh_age_seconds == null ? "never" : Number(d.contract_refresh_age_seconds).toFixed(1)+"s"} · ticker WS ${d.ticker_websocket_worker_state || "UNKNOWN"} · heartbeat ${d.websocket_heartbeat_age_seconds == null ? "never" : Number(d.websocket_heartbeat_age_seconds).toFixed(1)+"s"} · WS restarts ${d.ticker_websocket_restart_count ?? 0}</small>`
        : "";
      const brtiLine = f.name === "CF Benchmarks BRTI"
        ? `<small class="muted">WS ${d.websocket_worker_state || "UNKNOWN"} · subscription ${d.subscription_state || "UNKNOWN"} · entitlement ${d.entitlement_state || "UNKNOWN"} · REST ${d.rest_worker_state || "UNKNOWN"} · official tick ${d.last_official_tick_age_seconds == null ? "never" : Number(d.last_official_tick_age_seconds).toFixed(1)+"s"} old · WS restarts ${d.websocket_restart_count ?? 0} · REST restarts ${d.rest_restart_count ?? 0}</small>`
        : "";
      const spotLine = f.name === "Primary Spot Feed"
        ? `<small class="muted">active stream ${escapeFeedText(d.active_stream || "UNKNOWN")} · Binance failures ${d.binance_failures ?? 0} · last Binance error: ${escapeFeedText(d.last_binance_error || "none")} · Coinbase Level 2: ${d.coinbase_level2_bid_levels ?? 0} bid / ${d.coinbase_level2_ask_levels ?? 0} ask levels · trade-flow integrity ${d.trade_stream_integrity_ok ? "VERIFIED" : "UNVERIFIED"}</small>`
        : "";
      return `<div class="kv"><span><i class="feed-dot st-${f.status}"></i>${f.name}</span><span>${f.status} ${f.age_seconds!=null?"("+Number(f.age_seconds).toFixed(1)+"s)":""} — ${f.detail}${kalshiLine}${brtiLine}${spotLine}</span></div>`;
    }).join("");
  }
  // Feed telemetry must refresh independently of prediction snapshots. If spot
  // data stops, the last websocket snapshot may remain unchanged while these
  // statuses correctly age into STALE/UNAVAILABLE.
  async function fetchFeeds() {
    try {
      const res = await fetch("/api/feeds", {cache:"no-store"});
      if (!res.ok) return;
      const payload = await res.json();
      renderFeedStatuses(payload.feeds);
    } catch(e) {}
  }
  async function fetchOrchestratorHealth() {
    const systemEl = document.getElementById("system-health");
    const marketEl = document.getElementById("market-health");
    try {
      const res = await fetch("/api/orchestrator/health", {cache:"no-store"});
      if (!res.ok) throw new Error("Health endpoint returned HTTP " + res.status);
      const h = await res.json();
      const resourceEl = document.getElementById("resource-health");
      const resources = h.resource_metrics || {};
      const mib = (value) => value != null && Number.isFinite(Number(value)) ? (Number(value) / 1048576).toFixed(1) : null;
      if (resources.available === true) {
        const cpuValue = resources.cgroup_cpu_percent_of_limit ?? resources.process_cpu_percent_one_core;
        const cpuBasis = resources.cgroup_cpu_percent_of_limit != null ? "of quota" : "of one core";
        const cpuText = cpuValue == null ? "CPU --" : `CPU ${Number(cpuValue).toFixed(1)}% ${cpuBasis}`;
        const memoryCurrent = mib(resources.cgroup_memory_current_bytes);
        const memoryLimit = mib(resources.cgroup_memory_limit_bytes);
        const memoryPercent = resources.cgroup_memory_percent != null && Number.isFinite(Number(resources.cgroup_memory_percent))
          ? ` (${Number(resources.cgroup_memory_percent).toFixed(1)}%)` : "";
        const memoryText = memoryCurrent !== null && memoryLimit !== null
          ? `container RAM ${memoryCurrent}/${memoryLimit} MB${memoryPercent}`
          : `process RAM ${mib(resources.process_rss_bytes)} MB`;
        const rssText = mib(resources.process_rss_bytes);
        resourceEl.textContent = `${cpuText} · ${memoryText} · RSS ${rssText === null ? "--" : rssText + " MB"}`;
        resourceEl.style.color = "var(--muted)";
      } else {
        resourceEl.textContent = "CPU / RAM telemetry unavailable";
        resourceEl.style.color = "var(--wait)";
      }
      systemEl.textContent = h.health || "UNKNOWN";
      systemEl.style.color = h.health === "HEALTHY" ? "var(--up)" : (h.health === "DEGRADED" || h.health === "STOPPED" ? "var(--down)" : "var(--wait)");
      const guard = h.integrity_guard || {};
      const guardStatus = guard.status || "UNKNOWN";
      const issueCount = Number(guard.issue_count || 0);
      marketEl.textContent =
        (h.market_data_health === "READY" ? "MARKET DATA READY" : "MARKET DATA DEGRADED")
        + ` · SATGUARD ${guardStatus} (${issueCount} issues)`;
      marketEl.style.color =
        guardStatus === "DEGRADED" ? "var(--down)" :
        (guardStatus === "HEALTHY" && h.market_data_health === "READY" ? "var(--up)" : "var(--wait)");
    } catch(e) {
      const detail = e && e.message ? e.message : "unknown health request error";
      systemEl.textContent = "UNAVAILABLE";
      systemEl.style.color = "var(--down)";
      marketEl.textContent = "Health check failed · " + detail;
      marketEl.style.color = "var(--wait)";
      document.getElementById("resource-health").textContent = "CPU / RAM telemetry unavailable";
    }
  }
  async function fetchAbsorptionReversalStats() {
    try {
      const res = await fetch("/api/absorption-reversal/stats", {cache:"no-store"});
      if (!res.ok) return;
      const stats = await res.json();
      const accuracy = (value) => value == null ? "--" : `${Number(value).toFixed(1)}%`;
      document.getElementById("ar-scored").textContent =
        `${stats.directional_correct} / ${stats.directional_incorrect} / ${accuracy(stats.directional_accuracy_pct)} (${stats.directional_scored} settled)`;
      document.getElementById("ar-confirmed-scored").textContent =
        `${stats.confirmed_reversals_correct} / ${stats.confirmed_reversals_incorrect} / ${accuracy(stats.confirmed_reversal_accuracy_pct)} (${stats.confirmed_reversals_scored} settled)`;
    } catch (error) {}
  }
  async function fetchStorageHealth() {
    const statusEl = document.getElementById("storage-health-status");
    const set = (id, value) => { document.getElementById(id).textContent = value == null ? "--" : String(value); };
    try {
      const res = await fetch("/api/storage/health", {cache:"no-store"});
      if (!res.ok) throw new Error("Storage health endpoint unavailable");
      const h = await res.json();
      const counts = h.record_counts || {};
      const persistent = h.persistent_storage || {};
      const healthy = h.status === "HEALTHY" && (h.storage_type === "POSTGRESQL" ? h.connection_check === "ok" : h.integrity_check === "ok");
      statusEl.textContent = h.status || "UNKNOWN";
      statusEl.style.color = healthy ? "var(--up)" : "var(--down)";
      set("storage-backend", h.provider === "SUPABASE" ? "SUPABASE / POSTGRESQL" : (h.storage_type || "UNKNOWN"));
      set("storage-file", "NOT APPLICABLE");
      set("storage-journal", h.journal_mode || "--");
      set("storage-integrity", h.integrity_check || "--");
      set("storage-persistence", h.provider === "SUPABASE" ? "SUPABASE MANAGED" : "UNAVAILABLE");
      const formatStorageMB = (bytes) => bytes != null
        ? (Number(bytes) / 1048576).toFixed(2) + " MB" : "--";
      set("storage-size", formatStorageMB(h.database_size_bytes));
      const quotaBytes = Number(h.database_size_quota_bytes || 0);
      const databaseBytes = Number(h.database_size_bytes || 0);
      const quotaPercent = h.database_size_percent_of_quota;
      const quotaText = quotaBytes > 0
        ? formatStorageMB(databaseBytes) + " / " + formatStorageMB(quotaBytes)
          + (quotaPercent != null ? " (" + Number(quotaPercent).toFixed(1) + "%)" : "")
        : "Not configured";
      set("storage-quota", quotaText);
      const tableSizes = h.table_size_bytes || {};
      set("storage-size-settlement-radar", formatStorageMB(tableSizes.settlement_win_radar_observations));
      set("storage-size-multi-exchange", formatStorageMB(tableSizes.multi_exchange_reference));
      set("storage-size-prediction-history", formatStorageMB(tableSizes.prediction_observations));
      set("storage-size-leadership-raw", formatStorageMB(tableSizes.radar_leadership_raw_observations));
      set("storage-size-absorption", formatStorageMB(tableSizes.absorption_reversal_observations));
      const formatStorageCount = (value) => value == null
        ? "--" : (h.record_counts_estimated ? "~" : "") + Number(value).toLocaleString();
      set("storage-predictions", formatStorageCount(counts.predictions));
      set("storage-observations", formatStorageCount(counts.prediction_observations));
      set("storage-absorption-observations", formatStorageCount(counts.absorption_reversal_observations));
      set("storage-forecast-locks", formatStorageCount(counts.forecast_locks));
      set("storage-trades-exchange", formatStorageCount(counts.trades)+" / "+formatStorageCount(counts.multi_exchange_reference));
      const storageNote = document.getElementById("storage-note");
      const staleCountTables = Array.isArray(h.record_counts_stats_stale_tables)
        ? h.record_counts_stats_stale_tables : [];
      const countStatsNote = staleCountTables.length
        ? " Row-count estimates hidden for " + staleCountTables.length + " tables with stale PostgreSQL statistics."
        : " Row counts are approximate PostgreSQL statistics.";
      if (h.provider === "SUPABASE" && h.connection_check === "ok") {
        if (h.database_size_over_quota === true) {
          storageNote.textContent = "WARNING: " + (h.database_size_quota_label || "Configured database-size quota")
            + " exceeded. Database usage is " + quotaText
            + ". This is separate from the project's physical disk limit; archive history or adjust the configured quota before service restrictions occur."
            + countStatsNote;
          storageNote.style.color = "var(--down)";
        } else {
          storageNote.textContent = "Supabase PostgreSQL is active. Database/table sizes are measured;"
            + countStatsNote;
          storageNote.style.color = "";
        }
      } else {
        storageNote.textContent = "Supabase PostgreSQL connection is unavailable. Check the private DATABASE_URL secret and database connectivity.";
        storageNote.style.color = "var(--down)";
      }
    } catch(e) {
      statusEl.textContent = "UNAVAILABLE";
      statusEl.style.color = "var(--down)";
      document.getElementById("storage-note").textContent = "Storage diagnostics could not be loaded. No storage settings were changed.";
    }
  }
  const STATE_POLL_INTERVAL_MS = 3000;
  const STATE_FETCH_TIMEOUT_MS = 7000;
  let dashboardSocket = null;
  let wsReconnectTimer = null;
  let statePollTimer = null;
  let statePollInFlight = false;
  let lastStateReceivedPerfMs = null;
  let lastSnapshotServerEpochMs = null;
  const FORECAST_STALE_AFTER_MS = 12000;

  function setStreamStatus(label, color) {
    const wsEl = document.getElementById("ws-status");
    if (!wsEl) return;
    wsEl.textContent = label;
    wsEl.style.color = color;
  }

  function currentSnapshotAgeMs() {
    if (lastStateReceivedPerfMs === null) return Number.POSITIVE_INFINITY;
    const transportAgeMs = performance.now() - lastStateReceivedPerfMs;
    const serverSnapshotAgeMs = lastSnapshotServerEpochMs === null
      ? 0 : Math.max(0, estimatedServerNowMs() - lastSnapshotServerEpochMs);
    return Math.max(transportAgeMs, serverSnapshotAgeMs);
  }

  function markForecastStale(reason) {
    const badge = document.getElementById("final-badge");
    const rationale = document.getElementById("final-rationale");
    if (!badge || !rationale) return;
    // No snapshot received yet is itself a stale/unavailable forecast.
    const ageMs = currentSnapshotAgeMs();
    if (ageMs < FORECAST_STALE_AFTER_MS) return;
    badge.textContent = "STALE";
    badge.className = "badge sig-WAIT";
    document.getElementById("final-conf").textContent = "STALE";
    document.getElementById("up-prob").textContent = "STALE";
    document.getElementById("down-prob").textContent = "STALE";
    document.getElementById("up-bar").style.width = "0%";
    document.getElementById("down-bar").style.width = "0%";
    document.getElementById("directional-signal").textContent = "Forecast unavailable · waiting for fresh server evidence";
    rationale.textContent = "STALE FORECAST — " + reason + ". Previous probabilities are hidden until a fresh state snapshot arrives.";
  }

  async function fetchStateSnapshot() {
    if (statePollInFlight) return;
    statePollInFlight = true;
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), STATE_FETCH_TIMEOUT_MS);
    try {
      const res = await fetch("/api/state", {cache:"no-store", signal:controller.signal});
      if (!res.ok) throw new Error(`State endpoint returned HTTP ${res.status}`);
      const snapshot = await res.json();
      if (snapshot && snapshot.status !== "warming_up") {
        updateUI(snapshot);
        lastStateReceivedPerfMs = performance.now();
      }
      if (!dashboardSocket || dashboardSocket.readyState !== WebSocket.OPEN) {
        setStreamStatus("POLLING FALLBACK", "var(--wait)");
      }
    } catch (error) {
      const detail = error && error.name === "AbortError"
        ? "state request timed out after " + STATE_FETCH_TIMEOUT_MS + "ms"
        : (error && error.message ? error.message : "unknown state request error");
      if (!dashboardSocket || dashboardSocket.readyState !== WebSocket.OPEN) {
        setStreamStatus("API POLL FAILED · " + detail, "var(--down)");
      }
      markForecastStale(detail);
    } finally {
      clearTimeout(timeoutId);
      statePollInFlight = false;
    }
  }

  function scheduleStatePoll(delayMs = STATE_POLL_INTERVAL_MS) {
    if (statePollTimer !== null) clearTimeout(statePollTimer);
    statePollTimer = setTimeout(async () => {
      // An OPEN WebSocket can still be silent or repeatedly deliver an old
      // snapshot. Resume HTTP polling when snapshot freshness falls behind.
      if (!dashboardSocket || dashboardSocket.readyState !== WebSocket.OPEN
          || currentSnapshotAgeMs() > 6000) {
        await fetchStateSnapshot();
      }
      scheduleStatePoll(STATE_POLL_INTERVAL_MS);
    }, delayMs);
  }

  function connectWS() {
    if (dashboardSocket && (
      dashboardSocket.readyState === WebSocket.CONNECTING ||
      dashboardSocket.readyState === WebSocket.OPEN
    )) return;

    setStreamStatus("CONNECTING", "var(--wait)");
    let socket;
    try {
      socket = new WebSocket(`${location.protocol==="https:"?"wss:":"ws:"}//${location.host}/ws`);
      dashboardSocket = socket;
    } catch (error) {
      dashboardSocket = null;
      setStreamStatus("POLLING FALLBACK", "var(--wait)");
      if (wsReconnectTimer === null) {
        wsReconnectTimer = setTimeout(() => {
          wsReconnectTimer = null;
          connectWS();
        }, 2000);
      }
      scheduleStatePoll(0);
      return;
    }

    socket.onopen = () => {
      if (dashboardSocket !== socket) return;
      if (wsReconnectTimer !== null) {
        clearTimeout(wsReconnectTimer);
        wsReconnectTimer = null;
      }
      setStreamStatus("LIVE STREAM", "var(--up)");
    };
    socket.onmessage = (event) => {
      if (dashboardSocket !== socket) return;
      try {
        updateUI(JSON.parse(event.data));
        setStreamStatus("LIVE STREAM", "var(--up)");
      } catch (error) {
        setStreamStatus("STREAM DATA ERROR", "var(--down)");
      }
    };
    socket.onerror = () => {
      if (dashboardSocket === socket) socket.close();
    };
    socket.onclose = () => {
      if (dashboardSocket !== socket) return;
      dashboardSocket = null;
      setStreamStatus("POLLING FALLBACK", "var(--wait)");
      scheduleStatePoll(0);
      if (wsReconnectTimer === null) {
        wsReconnectTimer = setTimeout(() => {
          wsReconnectTimer = null;
          connectWS();
        }, 2000);
      }
    };
  }
  function scheduleNoOverlap(fn, intervalMs) {
    let running = false;
    const run = async () => {
      if (running) return;
      running = true;
      try { await fn(); } finally { running = false; }
    };
    run();
    setInterval(run, intervalMs);
  }
  connectWS();
  scheduleStatePoll(0);
  syncServerClock();
  setInterval(syncServerClock, 15000);
  setInterval(tickTimers, 250);
  setInterval(() => markForecastStale("no fresh state received for " + FORECAST_STALE_AFTER_MS + "ms"), 1000);
  scheduleNoOverlap(fetchFeeds, 10000);
  scheduleNoOverlap(fetchMultiExchange, 10000);
  scheduleNoOverlap(fetchOrchestratorHealth, 10000);
  scheduleNoOverlap(fetchStorageHealth, 30000);
  scheduleNoOverlap(fetchAbsorptionReversalStats, 30000);
  scheduleNoOverlap(fetchCheckpointComparison, 60000);
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return DASHBOARD_HTML

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=False)
