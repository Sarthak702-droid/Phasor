# PHASOR (GridPulse DT) — System Design, Database Architecture & DSA Blueprint

> **Tagline**: *Predict the fault before the blackout.*
> **Architecture Style**: Modular Monolith (Python 3.12 + FastAPI) + Async ML Worker + Unified PostgreSQL 16 (TimescaleDB + PostGIS) + Redis 7 Cache/Streams/PubSub.

---

## 1. High-Level System Architecture & Data Flow

PHASOR unifies two fundamentally opposite workloads in Indian DISCOM operations without microservice sprawl or ETL synchronization bugs:
1. **OLTP & Geospatial Asset/Dispatch State**: Sub-divisions, 11 kV feeders, Distribution Transformers (DTs), repair vendors, field crews, and ACID-locked work orders.
2. **Append-Heavy Time-Series Telemetry**: 15-minute CSV/MDMS loading profiles (35,040 rows/DT/year) + Phase-2 5-second ESP32 IoT sensor bursts (`POST /api/v1/iot/telemetry`).

### Request & Data Planes
1. **Hot Read Plane (`<10ms` SLA)**:
   - `GET /api/v1/dispatch/queue` reads pre-ranked Top-K DTs directly from **Redis Sorted Sets (`ZSET`)** + **Redis Hashes (`HSET`)** using a **Cache-Aside + Write-Through Invalidation** strategy.
2. **Ingestion & Asynchronous ML Plane**:
   - CSV uploads (`POST /api/v1/ingestion/upload/{source_type}`) validate rows in streaming chunks, quarantine invalid records to `ingestion_quarantine_rows`, deduplicate `(dt_id, ts)` via PostgreSQL `ON CONFLICT`, publish a domain job to a **Redis Stream (`phasor:ml:jobs`)**, and immediately return `202 Accepted` with a job tracker ID.
   - `ml_worker` consumes jobs via Redis Consumer Groups, computes rolling 7d/30d/90d stress features from TimescaleDB Continuous Aggregates, extracts Hinglish NLP fault tags, runs **LightGBM + Lifelines Cox Survival + SHAP TreeExplainer + Isolation Forest Anomaly Detection**, updates `risk_predictions`, and atomically refreshes the Redis `ZSET` rank cache.
3. **Real-Time IoT & Hysteresis Plane (Phase-2 Ready)**:
   - `POST /api/v1/iot/telemetry` passes through a **Redis Sliding-Window Rate Limiter**, updates the DT's **Heartbeat Liveness Watchdog (`ZSET`)**, runs **Welford Online Z-score** & **EWMA Thermal-to-Load Coupling**, applies **Threshold Hysteresis** (prevents alert flapping), auto-promotes breaching DTs in the Redis `ZSET` to Rank #1, and fans out live telemetry over **WebSockets** via **Redis Pub/Sub**.
4. **Offline-First Field Lineman Sync Plane**:
   - `POST /api/v1/field/sync` enforces **Idempotency Keys** (`idempotency_records`), validates transitions through a strict **Work-Order Finite State Machine (`WorkOrderFSM`)**, and writes verified ground-truth outcomes (`FAULT_FOUND`, `PREVENTED`, `FALSE_ALARM`) back into `maintenance_logs` to close the ML retraining loop.

---

## 2. Database Design (PostgreSQL 16 + TimescaleDB + PostGIS)

### Core Tables & Storage Engines

| Table | Engine / Feature | Primary Key | Critical Indexes | Workload Served |
|---|---|---|---|---|
| `subdivisions` | Standard PostgreSQL + PostGIS | `subdivision_code` | `GiST(depot_point)` | Sub-division hierarchy & crew depot routing origin |
| `feeders` | Standard PostgreSQL + PostGIS | `feeder_id (UUID)` | `B-Tree(subdivision_code)`, `GiST(route_geom)` | 11 kV feeder filtering & map line overlays |
| `repair_vendors` | Standard PostgreSQL | `vendor_id (UUID)` | `B-Tree(quality_score)` | Repeat-failure vendor audit |
| `crews` | Standard PostgreSQL + PostGIS | `crew_id (UUID)` | `B-Tree(subdivision_code, is_available)` | Crew availability & dispatch load balancing |
| `distribution_transformers` | Standard PostgreSQL + PostGIS | `dt_id (UUID)` | `GiST(geo_point)`, `B-Tree(feeder_id, status)`, Partial `iot_node_id` | Asset master, map clustering, IoT node lookup |
| `dt_loading_telemetry` | **TimescaleDB Hypertable** (7-day chunks, compressed >30d) | `(dt_id, ts)` | `B-Tree(dt_id, ts DESC)` | 7d/30d/90d rolling overload & phase unbalance |
| `dt_hourly_telemetry_cagg` | **TimescaleDB Continuous Aggregate** | `(dt_id, bucket)` | Materialized hourly buckets | Instant 30-day sparklines & rolling ML features |
| `maintenance_logs` | Standard PostgreSQL | `log_id (UUID)` | `B-Tree(dt_id, logged_at DESC)`, `GIN(nlp_fault_tags)`, `GIN(fault_categories)` | Highlighted work notes & `@>` fault tag filtering |
| `risk_predictions` | Standard PostgreSQL | `prediction_id (UUID)` | Partial Unique `(dt_id) WHERE is_latest`, Partial `(composite_priority_score DESC) WHERE is_latest` | Sub-10ms Top-20 Risk Queue & SHAP drawer |
| `dispatch_work_orders` | Standard PostgreSQL | `order_id (UUID)` | **Partial Unique `(dt_id) WHERE status IN ('OPEN','DISPATCHED','IN_PROGRESS')`** | ACID double-dispatch lock + FSM + field outcome |
| `ingestion_jobs` & `ingestion_quarantine_rows` | Standard PostgreSQL | `job_id (UUID)` | `B-Tree(file_sha256)`, `B-Tree(job_id)` | Idempotent CSV upload & bad-row diagnostics |
| `idempotency_records` | Standard PostgreSQL | `idempotency_key` | `B-Tree(expires_at)` | Exactly-once offline PWA mutation sync |
| `model_registry_runs` | Standard PostgreSQL | `run_id (UUID)` | `B-Tree(trained_at DESC)` | Recall@Top-10% & Lift vs. Age baseline tracking |

### Concurrency & Consistency Guarantees
- **No Double-Dispatch**: Two engineers clicking "Dispatch Crew" on `DT-042` at the exact same millisecond hit `SELECT ... FOR UPDATE` + PostgreSQL's partial unique index `uq_active_work_order_per_dt`. Winner gets `201 Created`, runner-up gets a clean `409 Conflict` citing the active work order.
- **Optimistic Concurrency Control (`version` column)**: Work-order checklist updates and asset updates verify `version` to prevent lost updates.

---

## 3. Domain-Specific Data Structures & Algorithms (`app/core/dsa/`)

1. **`FaultTrieMatcher` — Aho-Corasick Automaton (`fault_aho_corasick.py`)**
   - **Problem**: Indian lineman notes mix English, Hindi transliteration (`"tel tapak rha"`, `"fuse uda"`, `"bushing me spark"`, `"jumper dhila"`), and shorthand (`"DTR"`, `"HT"`, `"AB sw"`). Running 50+ regexes over 50,000 logs is `O(N * P * L)`.
   - **Solution**: Multi-pattern **Aho-Corasick Automaton** (Trie + BFS failure links + dictionary suffix links) compiled once at startup. Scans any work note in **`O(L + Z)`** single-pass time (`<1ms`), returning exact `(start, end)` character offsets for UI highlighting, canonical fault category (12 standardized tags), and severity weight.

2. **`SlidingWindowOverloadTracker` + `WelfordOnlineStats` + `EWMAThermalCoupler` (`sliding_window.py`)**
   - **Problem**: Extracting rolling peak stress, consecutive overload streaks (`>85%` & `>100%` kVA), and sudden load-drop/thermal decoupling anomalies across 15-min and 5-sec streams.
   - **Solution**:
     - **Monotonic Deque (`collections.deque`)** tracks rolling window maxima in amortized **`O(1)`** per point.
     - **Welford's Online Algorithm** computes numerically stable streaming mean and variance in **`O(1)` space** for instant Z-score anomaly detection (e.g., sudden load drop or neutral current spike).
     - **EWMA Thermal-to-Load Coupling** compares exponentially smoothed oil temperature rise against `I²R` copper heating expectation (`ΔT_expected ∝ load_pct²`) to catch cooling/oil-leak failures before burnout.

3. **`DispatchPriorityRanker` — Top-K Min-Heap + Redis ZSET (`priority_ranker.py`)**
   - **Problem**: Ranking 150–400+ DTs per sub-division and instantly promoting a live ESP32 IoT breach to Rank #1.
   - **Solution**: Composite score `S = (prob_30d * avoided_cost_lakhs * criticality_weight) + iot_breach_boost`. Top-K extraction in **`O(N log K)`** using a size-K Min-Heap in Python and **`O(log N)`** score mutations in Redis `ZADD`.

4. **`CrewRouteOptimizer` — Nearest-Neighbor + 2-Opt TSP (`route_optimizer.py`)**
   - **Problem**: "Optimize Crew Route" feature must order the Top-K Critical DTs from the sub-division depot into the shortest practical road/Haversine tour.
   - **Solution**: Computes geodesic/PostGIS distance matrix, constructs initial tour via Greedy Nearest-Neighbor (`O(K²)`), and eliminates crossing paths via **2-Opt Local Search** (`O(K²)` per pass) in `<2ms`.

5. **`WorkOrderFSM` — Finite State Machine (`work_order_fsm.py`)**
   - **Problem**: Offline field apps and concurrent web actions can send out-of-order status changes.
   - **Solution**: Explicit directed transition graph enforcing valid state changes and required evidence (e.g. `field_outcome` mandatory when closing).

6. **`SlidingWindowRateLimiter` (`rate_limiter.py`)**
   - **Problem**: Faulty ESP32 firmware in a reboot loop can flood `POST /api/v1/iot/telemetry`.
   - **Solution**: Redis Sorted-Set sliding-window rate limiter per `iot_node_id` (`O(log M)` per request).
