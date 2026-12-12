# SATSIGNAL BTC 15M

A FastAPI monitoring and prediction service for BTC 15-minute Kalshi markets. This is a separately named project; it does not modify the legacy SATSIGNAL platform or SATBOT.

## Safety status

- This release is **paper-only**. The execution manager cannot submit demo or production orders.
- Paper entries require an active official `KXBTC15M` contract, an official strike, and a real Kalshi ask quote.
- Synthetic fallback windows are dashboard-only and cannot generate paper trades or enter the official prediction scoreboard.
- The scoreboard counts one official prediction lock per contract. Live engine snapshots are stored separately as observations and never inflate prediction totals. A directional Final Decision must agree on two consecutive one-second evaluations for the same official contract before it locks; WAIT, reversal, or contract rollover resets confirmation. If no confirmed direction exists at the 65-second final-entry cutoff, WAIT is locked. Locks are immutable and settlement grades only the lock.
- `/api/prediction-observations` returns the separate rolling observation history for analysis (limit 1,000; optional contract ticker filter).
- `/api/absorption-reversal/history` returns event-level absorption/reversal research observations (limit 2,000; optional contract ticker filter); `/api/absorption-reversal/stats` reports settlement-graded results with Kalshi-verified outcomes separated from price-proxy grades. These observations are research-only and do not affect UP/DOWN/WAIT decisions or execution.
- `/api/forecast` exposes Engine F and its independent lock state; `POST /api/forecast/lock` manually locks a current, fresh, directional forecast for an official Kalshi contract.
- Prediction accuracy is based on settled official-contract locks. Pending locks are not wins or losses; WAIT signals are excluded from directional accuracy.
- Paper-trading P&L is reported separately from prediction accuracy.
- No prediction strategy is proven profitable. The probabilities are heuristic estimates, not calibrated guarantees.

## Six engines (preserved)

A. Evidence: trade flow, delta/CVD, order-book imbalance, momentum, RSI, volatility, strike distance and structure.
B. Weakness: stale feeds, absorption, low-volume drift, book/tape conflict and exhaustion.
C. Regime: stable, shaky or high-risk reversal regime.
D. Early: opening-window probability estimate.
E. Final: combines evidence, weakness, regime and early-engine agreement into UP/DOWN/WAIT.
F. Forecast: independent strike-distance/tape probability with its own immutable manual lock per official contract. F does not modify Engine E's automatic official lock or place trades.
Radar Market-Control Intelligence reports dominant aggressor separately from effective control, compares pressure with price response/structure/order-book evidence, and flags when aggressive flow is absorbed. Its raw 15-second leader and 60-second control margin are retained for diagnostics, while production display/decision inputs pass through contract-scoped time hysteresis: 3 seconds for initial developing leadership, 6 seconds for a developing-leader reversal, 4 seconds for initial confirmed control, and 6 seconds for a strong control reversal. A 6-second EWMA and a short neutral-release window prevent one-second noise from flipping the stable side. Unconfirmed absorption and inadequate/stale evidence force control to WAIT immediately; an already-qualified absorption reversal can still transfer control immediately, but does not inherit an oppositely signed raw composite margin. A contract change or observation gap resets the filter. An absorption watch alone withholds a control declaration; only a confirmed reversal can directly transfer control. It is exposed in the live dashboard, `/api/engines`, and `/api/radar/leadership`. Only a READY, adequate-quality confirmed absorption reversal can act as a conservative SATSIGNAL evidence consistency gate: it can withhold an otherwise directional verdict when confirmed reversal evidence opposes the Evidence/Forecast direction, but it cannot originate a direction or change the evidence score. Ordinary effective-control readings, provisional leadership, unconfirmed absorption, and low-quality/early radar reads remain observational. The radar report also carries Kalshi's YES-implied UP probability and quote spread as external market context. **Kalshi market odds are informational only**: they can be compared with SATSIGNAL's independent forecast and displayed as agreement/disagreement, but they cannot create, veto, or rewrite SATSIGNAL's UP/DOWN direction. Agreement is confirmation; disagreement is a diagnostic warning, not a command to follow Kalshi. Official CF Benchmarks BRTI remains the authoritative settlement-price reference. Cross-venue 15-second trade-flow consensus remains a separate evidence-quality control: each fresh venue contributes one normalized delta-ratio vote (minimum three classified trades, age no more than five seconds); at least two venues and a two-thirds directional majority are required. Raw volumes are never summed, so a single high-volume venue cannot dominate. Official locks, scoreboard grading, and execution safeguards remain separate and immutable.

The six-engine architecture is preserved. Engine F is an independent forecast and its manual per-contract lock is stored separately in Supabase; it does not affect Engine E scoring or execution. Reliability work hardens evidence inputs and gates: stale/missing order books degrade the forecast, short startup history is neutral for volume ratio, and a synthetic contract cannot produce an actionable final verdict.

## Local run (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:TRADING_MODE = "paper"
$env:DATABASE_URL = "postgresql://USER:PASSWORD@HOST:PORT/postgres?sslmode=require"
.\.venv\Scripts\python.exe -m app.main
```

Open `http://localhost:8000`. API docs: `/docs`; process health (including storage status): `/api/health`; detailed PostgreSQL connection health and record counts: `/api/storage/health`; scoreboard: `/api/scoreboard`.

## Deployment and persistence

Supabase PostgreSQL is the only supported persistence backend. Set `DATABASE_URL` as a private hosting secret using the Supabase PostgreSQL connection string with TLS enabled (`sslmode=require`). Startup fails clearly when it is missing or cannot connect; the app never creates a local file database or in-memory substitute. No Hostless disk volume is required for ledger persistence.

## Feeds

- Binance aggregate trades and depth stream are primary.
- Coinbase WebSocket is fallback; its fallback order book is top-of-book only, not 20 levels.
- Kalshi polling accepts only currently active KXBTC15M markets with a valid official `floor_strike`.
- Official CF Benchmarks BRTI is streamed primarily from Kalshi's authenticated `cfbenchmarks_value_5hz` WebSocket channel (`index_ids: ["BRTI"]`) using the documented 5Hz production WebSocket endpoint and signed `/trade-api/ws/v2` handshake. The worker confirms the `subscribed` acknowledgement and checks the channel's `indexlist` for `BRTI` before treating the stream as available. If the 5Hz index or first tick is unavailable, it falls back to Kalshi's authenticated `cfbenchmarks_value` channel (about one tick per second), still for the official BRTI index. If both WebSocket channels are unavailable, a separate fallback worker polls Kalshi's authenticated `cfbenchmarks/latest_values?id=BRTI` endpoint every two seconds while the WebSocket reconnects; polling stops while WebSocket ticks are fresh. It accepts only a fresh, non-future, non-repeated upstream BRTI timestamp newer than the last accepted tick. The compact latest-values endpoint is used instead of downloading the recent `/values` time series. Reconnects use the supported production WebSocket host pair with exponential backoff. The REST passthrough is a recovery path, not a substitute benchmark; BRTI is never replaced by Binance, spot or a synthetic reference. The official BRTI value is the sole input to the strike-distance Z-score used by Forecast and FinalDecision; there is no spot/BRTI/synthetic weighted blend for that probability input. Primary spot trade flow and the matched spot order book remain separate microstructure evidence, while the synthetic benchmark is displayed as an independent observer and does not replace BRTI. A material primary-spot/BRTI disagreement across the Kalshi strike adds a weakness penalty. Missing entitlement leaves the BRTI component inactive rather than fabricating a value.

## SATSIGNAL Synthetic Benchmark (guarded supplemental mode)

The multi-exchange layer builds a clearly labeled synthetic BTC reference from independent public venues. It is **not official CF Benchmarks BRTI** and cannot replace or impersonate that feed.

- Coinbase BTC/USD Level 2, matches, and one-second heartbeat channels. The venue is eligible only after its BTC-USD subscriptions are confirmed and a valid initial snapshot is received; heartbeat messages maintain connection freshness while an unchanged book emits no updates.
- Kraken BTC/USD WebSocket v2 book and trade channels. The collector validates the book subscription acknowledgement and initial BTC/USD snapshot; Kraken heartbeat messages maintain freshness for unchanged books. A trade-channel error is reported separately and does not discard a valid order book.
- Bitstamp BTC/USD public order-book and ticker polling. The order-book and ticker requests are evaluated independently, so a ticker endpoint error cannot make a valid order book unavailable. A valid fresh HTTP order-book snapshot is required.
- Binance BTC/USDT is displayed as a comparison venue only and is not mixed into the USD reference.

The composite uses USD-quoted venue mid-prices, rejects venues more than 0.35% from the median, then calculates a capped depth-weighted mid-price from accepted venues. Near-market liquidity and imbalance are measured within 0.25% of mid. A composite is marked LIVE only when at least two accepted USD venues are fresh; otherwise it is PARTIAL or UNAVAILABLE. This is an independent estimate, **not official CF Benchmarks BRTI**.
- Coinbase and Kraken trade prints are normalized to aggressor-side BUY/SELL flow (Coinbase maker-side is inverted). Rolling 15s, 60s, and 180s windows expose buy volume, sell volume, net BTC delta, delta ratio, trade count, and unclassified volume. Quiet windows are distinguished from unclassified flow. These trade-flow measurements remain shadow-only and are not prediction inputs.

The synthetic price reference is a supplemental shadow observer only. It requires at least two independent, fresh USD venues that agree within 0.35%; Binance BTC/USDT is comparison-only and never counts as a USD venue. The Evidence Engine uses official BRTI as the sole strike-distance probability input; the synthetic reference does not replace BRTI, change the tape/microstructure raw score, or supply a strike probability. If BRTI is unavailable, Forecast and FinalDecision remain non-actionable regardless of synthetic-reference availability. The dashboard and API also expose the shadow venue and trade-flow observations through:

- `/api/multi-exchange` — current venue/reference snapshot and comparison versus primary spot, official BRTI (when fresh), and strike.
- `/api/multi-exchange/history` — persisted observations.
- Shadow observations are recorded to Supabase PostgreSQL every five seconds while the orchestrator is evaluating and a primary spot price is available. Source ages are stored; stale spot/BRTI values are excluded from comparisons.

## Reliability safeguards

- Coinbase and Kraken book freshness uses the venue heartbeat only after a valid level2 snapshot is loaded on the current confirmed subscription; the actual time since the last book change remains exposed separately. Reconnecting or missing the initial snapshot invalidates the prior book until a new snapshot is received.
- Bitstamp order-book polling is independent from ticker polling. The reference counts only a valid two-sided, non-crossed BTC/USD order book; a ticker failure is diagnostic and does not discard a successful book fetch.
- Primary trades/books reject malformed, non-finite, crossed, future-dated and out-of-order data; source switching can recover across small exchange-clock offsets.
- Binance partial depth snapshots are timestamped at local receipt only when the documented `lastUpdateId` payload omits an exchange timestamp. A moving depth stream cannot keep a silent aggregate-trade price stream marked healthy: after the five-second trade-silence deadline, the existing Coinbase fallback is activated.
- Primary feeds use exchange event timestamps when available. Closed one-second bars use the actual final trade price from that second.
- Stale order-book depth is excluded from evidence and forces a degraded WAIT state.
- Order-book depth must match the active spot-feed source; after a Binance/Coinbase source switch, mismatched depth is excluded and the forecast waits for a matching book.
- Official contract selection requires a fresh, non-future Kalshi poll. Synthetic contracts remain non-actionable.
- Paper execution independently rechecks contract time, spot-feed freshness, Kalshi quote freshness, ticker identity, probability validity and one-entry-per-contract.
- Synthetic contracts are never graded using a later contract's fallback price.
- Official settlement reconciliation runs separately from the prediction loop, processes a bounded oldest-first batch with limited concurrency, and is cancelled cleanly at shutdown.
- Shadow trade flow rejects malformed/non-finite trades and does not duplicate primary Binance data into its independent comparison venue.

## Checkpoint ledger

Official KXBTC15M contracts receive an immutable 10-minute primary checkpoint, a separate 7-minute confirmation, and a conditional 5-minute backup when the primary was passed or not confirmed. A confirmed radar reversal is recorded as a separate warning; it does not rewrite the primary checkpoint or the official final lock. Checkpoint records are settled against the verified contract outcome and reported in the dashboard's per-checkpoint scoreboard. WAIT records remain passes/ungraded rather than losses. These records live in the dedicated PostgreSQL checkpoint ledger.

## Verified checkpoint comparison

`GET /api/checkpoints/backtest` compares the immutable 10-minute primary, 7-minute confirmation, conditional 5-minute backup, and 2-minute settlement-evidence checkpoint using only official KXBTC15M records joined to `KALSHI_VERIFIED` outcomes.

The report includes per-checkpoint directional accuracy, WAIT/pass rate, directional coverage, probability Brier score, and sample counts. It also reports a matched core cohort requiring 10m, 7m, and 2m records on the same contracts; a separate four-checkpoint cohort for the conditional 5m backup; and paired 10m/7m/5m-to-2m direction changes showing whether flips corrected or harmed the forecast. It also reports capture timing, late captures, and a strict on-time 2m matched cohort. WAIT is not counted as a directional loss. The 5m backup cohort is conditional by design and must not be presented as if it covered all contracts.

Only one immutable record per contract/checkpoint is accepted. Proxy-settled records, malformed tickers, unsupported checkpoint types, invalid probabilities, and unverified outcomes are excluded. The report is descriptive historical scoring, not a live accuracy guarantee or authorization to change production logic. Small samples are explicitly labelled limited.

## Research-only BRTI reversal replay

`GET /api/brti-reversal-gate/backtest` is an offline, read-only diagnostic. It evaluates persisted observations joined to an immutable `PRIMARY_10M` checkpoint and a `KALSHI_VERIFIED` settlement; it is not raw-tick replay and does not feed live predictions, warnings, locks, or execution.

The feature breakdown uses each eligible contract's first fresh official-BRTI observation opposing its checkpoint. Feature-cohort correctness is always scored using the direction at that first opportunity; whether a research warning later occurs is recorded separately, along with whether its direction matches the opportunity direction. Both warning and non-warning opportunities remain in the cohort, so warning rates and outcomes can be compared without replacing the original opportunity direction with a later event. Feature cohorts are descriptive, not causal proof or a production-ready decision rule. The chronological holdout must remain untouched during rule selection.

This endpoint is diagnostic only. Its results are not live accuracy, profitability, or authorization to change the production forecast engine.

### One-second raw radar research capture

The radar stability work also writes compact, immutable raw radar inputs to
`radar_leadership_raw_observations`, at most once per contract-second. The
record preserves raw leader/control/margin, evidence quality, absorption and
reversal flags, and official-BRTI freshness/price. The replay loader joins
these samples only to an immutable `PRIMARY_10M` checkpoint and a
`KALSHI_VERIFIED` settlement. Samples without that verified truth are
excluded. This capture is research-only and is not read by live prediction,
checkpoint, lock, warning, or execution paths.

The capture is intended to support a later chronological replay of the exact
time-based radar filter. It does not create historical one-second data for
contracts observed before this instrumentation is deployed; those older
30-second/10-second snapshots are too sparse to reconstruct the six-second
reversal timer reliably.

Run the read-only replay with:

```powershell
python scripts/run_radar_leadership_replay.py
```

The evaluator feeds each eligible contract's post-`PRIMARY_10M` raw samples,
in timestamp order, through the same `RadarLeadershipStabilityFilter` used
by the live radar. It reports raw versus stabilized final-direction coverage
and accuracy, reversal detection and delay, stale final samples, and a
chronological 70/30 development/holdout split by verified settlement time.
The holdout is reported separately and must not be used to tune the filter.
The script bypasses ledger initialization and performs SELECT-only replay
loading; it does not apply migrations or write to the database.

## Tests

Tests require `TEST_DATABASE_URL` to point to a dedicated disposable PostgreSQL test database. The test bootstrap routes the suite to this URL and clears the SATSIGNAL ledger tables before each test. Never point it at the production Supabase database.


```powershell
$env:TEST_DATABASE_URL = "postgresql://USER:PASSWORD@TEST-HOST:PORT/postgres?sslmode=require"
.\.venv\Scripts\python.exe -m pytest -q
```

### Contract countdown
The dashboard countdown uses the active contract's absolute `close_timestamp`, a millisecond server-time sync, and a monotonic browser clock. Clock sync is independent of prediction snapshots and the timer refreshes locally four times per second. The synthetic fallback window is aligned to exact UTC 900-second (15-minute) boundaries. The checkpoint timer is derived from the contract open timestamp and the configured 180-second interval.
