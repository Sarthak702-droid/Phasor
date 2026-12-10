<!-- ───────────────────────────── HERO ───────────────────────────── -->
<div align="center">

<a href="#-quickstart">
  <img src="assets/readme/hero.svg" alt="PHASOR — Predict the fault before the blackout." width="100%">
</a>

<br>

<p>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-0F172A?style=for-the-badge&logo=python&logoColor=93C5FD&labelColor=0B1120"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-async-1D4ED8?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=0B1120"></a>
  <a href="https://www.timescale.com/"><img alt="PostgreSQL + TimescaleDB" src="https://img.shields.io/badge/Postgres_16-Timescale_%C2%B7_PostGIS-1E3A8A?style=for-the-badge&logo=postgresql&logoColor=white&labelColor=0B1120"></a>
  <a href="https://redis.io/"><img alt="Redis" src="https://img.shields.io/badge/Redis_7-Streams_%C2%B7_ZSET_%C2%B7_PubSub-DC2626?style=for-the-badge&logo=redis&logoColor=white&labelColor=0B1120"></a>
  <br>
  <img alt="LightGBM" src="https://img.shields.io/badge/ML-LightGBM_%C2%B7_Cox_%C2%B7_SHAP-059669?style=for-the-badge&labelColor=0B1120">
  <img alt="Tests" src="https://img.shields.io/badge/tests-20_passing-059669?style=for-the-badge&logo=pytest&logoColor=white&labelColor=0B1120">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-475569?style=for-the-badge&labelColor=0B1120"></a>
</p>

**PHASOR (GridPulse DT)** is a predictive-maintenance and crew-dispatch engine for **11 kV distribution transformers** in Indian DISCOMs.<br>
It fuses 15-minute MDMS loading profiles, live ESP32 sensor bursts and Hinglish lineman notes into one ranked,<br>
explainable **"fix this transformer next"** queue — served in under 10 ms.

[**Quickstart**](#-quickstart) · [**Architecture**](#-architecture) · [**Data model**](#-database-design) · [**Algorithms**](#-algorithms-that-do-the-heavy-lifting) · [**API**](#-api-surface) · [**System design doc**](docs/SYSTEM_DESIGN.md)

</div>

<img src="assets/readme/divider.svg" width="100%" alt="">

## ⚡ Why PHASOR

A transformer that burns out takes a whole neighbourhood dark and costs a DISCOM lakhs of rupees in replacement, lost revenue and crew overtime. Most of those failures leave a trail first: chronic overload, phase unbalance, oil temperature drifting away from load, and lineman notes like *"tel tapak rha"* or *"bushing spark"* that nobody reads in time.

PHASOR reads that trail and turns it into action:

<table>
<tr>
<td width="33%" valign="top">

### 🔮 Predict
LightGBM 30-day failure probability, Cox survival curves for time-to-failure, Isolation Forest anomaly flags, and a **SHAP explanation for every score** so engineers can see *why* a DT is ranked.

</td>
<td width="33%" valign="top">

### 🎯 Prioritise
Composite score `S = P(fail₃₀) × avoided cost × criticality + IoT boost`, kept in a Redis sorted set. A live sensor breach jumps straight to **Rank #1**.

</td>
<td width="33%" valign="top">

### 🛠️ Dispatch
Crew routes optimised with nearest-neighbour + 2-opt, double-dispatch blocked at the database, offline field sync with idempotency keys, and verified outcomes fed back into retraining.

</td>
</tr>
</table>

<img src="assets/readme/divider.svg" width="100%" alt="">

## 🧩 Architecture

A **modular monolith** (FastAPI) plus one **async ML worker**, both backed by a single PostgreSQL 16 instance (TimescaleDB + PostGIS) and Redis 7. One database for OLTP, time series and geospatial data means no cross-store sync jobs to get wrong; Redis handles everything that has to be fast or asynchronous.

<p align="center">
  <img src="assets/readme/pipeline.svg" alt="Animated PHASOR data-flow diagram" width="100%">
</p>

<details>
<summary><b>🔍 The four request planes, explained</b></summary>
<br>

| Plane | Entry point | What happens | Guarantee |
|---|---|---|---|
| **Hot read** | `GET /api/v1/dispatch/queue` | Top-K DTs read straight from a Redis `ZSET` + `HASH` (cache-aside, write-through invalidation) | **< 10 ms** |
| **Ingestion → ML** | `POST /api/v1/ingestion/upload/{source_type}` | Chunked validation, bad rows to `ingestion_quarantine_rows`, `(dt_id, ts)` dedup via `ON CONFLICT`, job published to `phasor:ml:jobs` | **202 Accepted** + job id; idempotent by file SHA-256 |
| **Real-time IoT** | `POST /api/v1/iot/telemetry` | Rate limit → heartbeat watchdog → Welford z-score + EWMA thermal coupling → hysteresis → `ZSET` promotion → Pub/Sub → WebSocket | No alert flapping; flood-safe |
| **Field sync** | `POST /api/v1/dispatch/field/sync` | Idempotency key check → work-order FSM → ground truth into `maintenance_logs` | Exactly-once offline sync |

</details>

<details>
<summary><b>🧵 Sequence: two engineers click "Dispatch" on the same transformer at the same millisecond</b></summary>
<br>

```mermaid
sequenceDiagram
    autonumber
    participant A as Engineer A
    participant B as Engineer B
    participant API as FastAPI
    participant PG as PostgreSQL
    participant R as Redis ZSET

    par Simultaneous clicks
        A->>API: POST /dispatch/work-orders (DT-042)
    and
        B->>API: POST /dispatch/work-orders (DT-042)
    end
    API->>PG: BEGIN · SELECT … FOR UPDATE (DT-042)
    PG-->>API: row lock granted to A
    API->>PG: INSERT work order (OPEN)
    Note over PG: uq_active_work_order_per_dt<br/>partial unique index
    PG-->>API: COMMIT ✔
    API->>R: invalidate subdivision queue
    API-->>A: 201 Created
    API->>PG: B's INSERT (after lock released)
    PG-->>API: unique violation ✖
    API-->>B: 409 Conflict · cites active order
```

</details>

<img src="assets/readme/divider.svg" width="100%" alt="">

## 💾 Database design

PostgreSQL 16 with **TimescaleDB** for telemetry and **PostGIS** for the asset map. Schema lives in Alembic migrations `0001` → `0003`.

```mermaid
erDiagram
    SUBDIVISIONS ||--o{ FEEDERS : "feeds"
    SUBDIVISIONS ||--o{ CREWS : "stations"
    FEEDERS ||--o{ DISTRIBUTION_TRANSFORMERS : "supplies"
    DISTRIBUTION_TRANSFORMERS ||--o{ DT_LOADING_TELEMETRY : "hypertable"
    DISTRIBUTION_TRANSFORMERS ||--o{ MAINTENANCE_LOGS : "has notes"
    DISTRIBUTION_TRANSFORMERS ||--o{ RISK_PREDICTIONS : "scored by"
    DISTRIBUTION_TRANSFORMERS ||--o{ DISPATCH_WORK_ORDERS : "repaired via"
    CREWS ||--o{ DISPATCH_WORK_ORDERS : "assigned"
    REPAIR_VENDORS ||--o{ DISTRIBUTION_TRANSFORMERS : "last repaired"
    INGESTION_JOBS ||--o{ INGESTION_QUARANTINE_ROWS : "rejects"

    DISTRIBUTION_TRANSFORMERS {
        uuid dt_id PK
        uuid feeder_id FK
        geography geo_point "GiST"
        string iot_node_id "partial idx"
        string status
        int version "optimistic lock"
    }
    DT_LOADING_TELEMETRY {
        uuid dt_id PK
        timestamptz ts PK "7-day chunks"
        float load_pct
        float oil_temp_c
    }
    RISK_PREDICTIONS {
        uuid prediction_id PK
        uuid dt_id FK
        float prob_30d
        float composite_priority_score
        bool is_latest "partial unique"
        jsonb shap_drivers
    }
    DISPATCH_WORK_ORDERS {
        uuid order_id PK
        uuid dt_id FK "1 active per DT"
        string status "FSM"
        int version "optimistic lock"
        string field_outcome
    }
    MAINTENANCE_LOGS {
        uuid log_id PK
        uuid dt_id FK
        text raw_work_note
        jsonb nlp_fault_tags "GIN"
        text_array fault_categories "GIN"
    }
```

<details>
<summary><b>📋 Every table, engine and index</b></summary>
<br>

| Table | Engine / feature | Key indexes | Serves |
|---|---|---|---|
| `subdivisions` | PostGIS | `GiST(depot_point)` | Hierarchy, route origin |
| `feeders` | PostGIS | `B-Tree(subdivision_code)`, `GiST(route_geom)` | 11 kV filters, map lines |
| `repair_vendors` | — | `B-Tree(quality_score)` | Repeat-failure vendor audit |
| `crews` | PostGIS | `B-Tree(subdivision_code, is_available)` | Availability, load balancing |
| `distribution_transformers` | PostGIS | `GiST(geo_point)`, `B-Tree(feeder_id, status)`, partial `iot_node_id` | Asset master, clustering, IoT lookup |
| `dt_loading_telemetry` | **Timescale hypertable** (7-day chunks, compressed > 30 d) | `B-Tree(dt_id, ts DESC)` | Rolling overload, phase unbalance |
| `dt_hourly_telemetry_cagg` | **Continuous aggregate** | hourly buckets | Sparklines, ML features |
| `maintenance_logs` | — | `GIN(nlp_fault_tags)`, `GIN(fault_categories)` | Highlighted notes, `@>` tag filters |
| `risk_predictions` | — | partial unique `(dt_id) WHERE is_latest` | Top-20 queue, SHAP drawer |
| `dispatch_work_orders` | — | **partial unique `(dt_id) WHERE status IN (OPEN, DISPATCHED, IN_PROGRESS)`** | Double-dispatch lock |
| `ingestion_jobs` / `…_quarantine_rows` | — | `B-Tree(file_sha256)` | Idempotent uploads, diagnostics |
| `idempotency_records` | — | `B-Tree(expires_at)` | Exactly-once PWA sync |
| `model_registry_runs` | — | `B-Tree(trained_at DESC)` | Recall@Top-10 %, lift vs. age baseline |

</details>

<img src="assets/readme/divider.svg" width="100%" alt="">

## 🧠 Algorithms that do the heavy lifting

Each lives in [`backend/app/core/dsa/`](backend/app/core/dsa) and is unit-tested in [`tests/test_dsa.py`](backend/tests/test_dsa.py). Click to expand.

<details>
<summary><b>🔤 Aho-Corasick fault matcher</b> &nbsp;·&nbsp; <code>O(L + Z)</code> &nbsp;·&nbsp; <code>fault_aho_corasick.py</code></summary>
<br>

Lineman notes mix English, transliterated Hindi and shorthand: *"tel tapak rha"*, *"fuse uda"*, *"bushing spark"*, *"AB sw"*. Running 50+ regexes over 50,000 notes costs `O(N · P · L)`. PHASOR compiles one automaton at startup (trie + BFS failure links + dictionary suffix links) and scans each note in a **single pass under 1 ms**, returning character offsets for UI highlighting, one of 12 canonical fault categories and a severity weight.

```text
"DTR me tel tapak rha, bushing spark ho rha"
        └───┬───┘       └─────┬─────┘
      oil_leak (0.92)  bushing_crack (0.92)
```
</details>

<details>
<summary><b>📈 Sliding window + Welford + EWMA</b> &nbsp;·&nbsp; <code>O(1)</code> amortised &nbsp;·&nbsp; <code>sliding_window.py</code></summary>
<br>

- **Monotonic deque**: rolling window maximum and overload streaks (> 85 %, > 100 % kVA) in amortised `O(1)` per point.
- **Welford's online algorithm**: numerically stable streaming mean and variance in `O(1)` space, for instant z-scores on sudden load drops or neutral-current spikes.
- **EWMA thermal-to-load coupling**: compares smoothed oil-temperature rise with expected I²R heating (`ΔT ∝ load²`) to catch cooling failures and oil leaks before burnout.
</details>

<details>
<summary><b>🏆 Top-K priority ranker</b> &nbsp;·&nbsp; <code>O(N log K)</code> &nbsp;·&nbsp; <code>priority_ranker.py</code></summary>
<br>

A size-K min-heap extracts the Top-K in Python; Redis `ZADD` mutates a single score in `O(log N)`. That is what lets an IoT breach promote one DT to Rank #1 without re-ranking the whole sub-division.
</details>

<details>
<summary><b>🗺️ Crew route optimiser</b> &nbsp;·&nbsp; NN + 2-opt TSP &nbsp;·&nbsp; <code>route_optimizer.py</code></summary>
<br>

Builds a Haversine distance matrix from the depot, seeds a tour with greedy nearest-neighbour (`O(K²)`), then removes crossing edges with 2-opt local search. Runs in **under 2 ms** for a typical Top-K.
</details>

<details>
<summary><b>🔁 Work-order finite state machine</b> &nbsp;·&nbsp; <code>work_order_fsm.py</code></summary>
<br>

Offline phones retry, and requests arrive out of order. The FSM only allows legal transitions, treats a repeated transition as a no-op, and requires evidence where it matters: an assigned crew for `DISPATCHED`, a `field_outcome` to close.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> OPEN
    OPEN --> DISPATCHED: crew assigned
    OPEN --> IN_PROGRESS
    DISPATCHED --> IN_PROGRESS
    DISPATCHED --> VERIFIED_CLOSED: field_outcome
    IN_PROGRESS --> VERIFIED_CLOSED: field_outcome
    DISPATCHED --> FALSE_ALARM_CLOSED: FALSE_ALARM
    IN_PROGRESS --> FALSE_ALARM_CLOSED: FALSE_ALARM
    OPEN --> CANCELLED
    DISPATCHED --> CANCELLED
    IN_PROGRESS --> CANCELLED
    VERIFIED_CLOSED --> [*]
    FALSE_ALARM_CLOSED --> [*]
    CANCELLED --> [*]
```
</details>

<details>
<summary><b>🚦 Sliding-window rate limiter</b> &nbsp;·&nbsp; <code>O(log M)</code> &nbsp;·&nbsp; <code>rate_limiter.py</code></summary>
<br>

A Redis sorted-set window per `iot_node_id` (default 120 requests/min), so an ESP32 stuck in a reboot loop cannot flood `/iot/telemetry`.
</details>

<img src="assets/readme/divider.svg" width="100%" alt="">

## 🔌 API surface

Everything is under `/api/v1`. Interactive Swagger docs are served at **`/docs`** once the API is running.

<details>
<summary><b>🔐 Auth & audit</b> &nbsp;<code>/auth</code></summary>

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/auth/login` | Issue an access token |
| `GET` | `/auth/me` | Current user |
| `POST` | `/auth/iot-token` | Device token for an ESP32 node |
| `GET` | `/auth/audit-logs` | Audit trail |
</details>

<details>
<summary><b>🚨 Dispatch queue & field sync</b> &nbsp;<code>/dispatch</code></summary>

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/dispatch/queue` | Ranked Top-K queue (Redis hot path) |
| `GET` | `/dispatch/transformers/{dt_id}/drawer` | SHAP explanation, history, notes |
| `GET` | `/dispatch/transformers/{dt_id}/crew-brief` | Auto-generated crew checklist |
| `POST` | `/dispatch/transformers/{dt_id}/notes` | Add a maintenance note |
| `GET` `POST` | `/dispatch/work-orders` | List / create (409 on double-dispatch) |
| `GET` | `/dispatch/work-orders/{order_id}` | Work-order detail |
| `POST` | `/dispatch/work-orders/{order_id}/cancel` | Cancel through the FSM |
| `POST` | `/dispatch/route-optimize` | NN + 2-opt crew route |
| `GET` | `/dispatch/crews` | Crew availability |
| `POST` | `/dispatch/field/sync` · `/field/sync-batch` | Idempotent offline sync |
| `POST` `GET` | `/dispatch/field/photos` · `/field/photos/{photo_id}` | Evidence photos |
| `GET` | `/dispatch/field/crew/{crew_id}/assignments` | Crew's assignments |
| `GET` | `/dispatch/analytics/roi` · `/analytics/subdivisions` | ROI and sub-division analytics |
</details>

<details>
<summary><b>🗺️ Assets & GIS</b> &nbsp;<code>/assets</code></summary>

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/assets/subdivisions` · `/assets/feeders` | Hierarchy |
| `GET` | `/assets/feeders/geojson` · `/assets/map` | Map layers |
| `GET` | `/assets/nearby` | PostGIS radius search |
| `POST` | `/assets/transformers` | Register a DT |
| `PATCH` | `/assets/transformers/{dt_id}/pair-iot` | Pair an ESP32 node |
</details>

<details>
<summary><b>📥 Ingestion studio</b> &nbsp;<code>/ingestion</code></summary>

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/ingestion/templates/{source_type}` | Download a CSV template |
| `POST` | `/ingestion/preview/{source_type}` | Validate before committing |
| `POST` | `/ingestion/upload/{source_type}` | Upload → 202 + job id |
| `GET` | `/ingestion/jobs` · `/jobs/{job_id}` | Job status |
| `GET` | `/ingestion/jobs/{job_id}/quarantine` | Rejected rows with reasons |
</details>

<details>
<summary><b>🗣️ NLP · 📊 Risk & ML · 📡 IoT</b></summary>

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/nlp/parse` | Extract fault tags with offsets |
| `GET` | `/nlp/taxonomy` | 12 canonical fault categories |
| `PATCH` | `/nlp/notes/{log_id}/resolve` | Confirm or correct tags |
| `POST` | `/risk/score-batch` | Score DTs on demand |
| `GET` | `/risk/benchmarks` · `/risk/lift-curve` | Recall@Top-10 %, lift vs. age baseline |
| `POST` | `/iot/telemetry` | 5-second sensor burst |
| `GET` | `/iot/nodes` · `/iot/nodes/{dt_id}/stream-history` | Node health and history |
| `GET` `POST` | `/iot/alerts` · `/iot/alerts/{alert_id}/acknowledge` | Hysteresis alerts |
| `WS` | `/iot/ws/subdivisions/{subdivision_code}` | Live telemetry stream |
</details>

<details>
<summary><b>🧪 Try it with curl</b></summary>
<br>

```bash
# Ranked queue (hot path)
curl -s 'localhost:8088/api/v1/dispatch/queue?subdivision_code=BBSR-EAST&limit=3' | jq '.items'

# Parse a Hinglish lineman note
curl -s -X POST localhost:8088/api/v1/nlp/parse \
  -H 'content-type: application/json' \
  -d '{"raw_work_note": "DTR me tel tapak rha, bushing spark ho rha"}' | jq
```

Exact request and response shapes are in Swagger at `/docs`.
</details>

<img src="assets/readme/divider.svg" width="100%" alt="">

## 🚀 Quickstart

<p align="center">
  <img src="assets/readme/terminal.svg" alt="Animated terminal: docker compose up, seed, open docs" width="760">
</p>

### Option A: Docker (recommended)

```bash
git clone https://github.com/Sarthak702-droid/Phasor.git && cd Phasor
docker compose up -d --build                          # TimescaleDB :5444 · Redis :6389 · API :8088
docker compose exec api python -m app.seed.demo_seeder # demo sub-divisions, DTs, telemetry, scores
```

Open **http://localhost:8088/docs**.

### Option B: Local Python

```bash
docker compose up -d timescaledb redis                # databases only
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload                         # API on :8000
python -m app.workers.ml_worker                       # in a second terminal
```

<details>
<summary><b>📦 Datasets & ETL</b></summary>
<br>

Public datasets are mapped into PHASOR's schema so the models train on real signal:

| Raw source (`data/raw/`) | Processed (`data/processed/`) | Used for |
|---|---|---|
| ETTm1 / ETTh1 transformer load + oil temp | `phasor_ettm1_loading_telemetry.csv` | 15-min loading telemetry |
| Smart-grid transformer faults | `phasor_smart_grid_training_features.csv` | Risk-model training features |
| 11 kV three-phase faults | `phasor_11kv_3phase_faults.csv` | Fault labels |
| IoT relay incident reports + power-system fault GPS | `phasor_maintenance_notes.csv` | Maintenance notes for NLP |
| Open-Meteo Bhubaneswar hourly | — | Weather stress features |

```bash
cd backend
python -m app.seed.download_datasets       # fetch raw data
python -m app.seed.etl_external_datasets   # build data/processed/*
```
</details>

<details>
<summary><b>✅ Tests</b></summary>
<br>

```bash
cd backend && pytest -q
```

| Suite | Covers |
|---|---|
| `test_dsa.py` | Aho-Corasick, sliding window, Welford, ranker, 2-opt, FSM |
| `test_api_e2e.py` | End-to-end API flows through the ASGI app |
| `test_concurrency.py` | Simultaneous dispatch → exactly one `201`, one `409` |
</details>

<img src="assets/readme/divider.svg" width="100%" alt="">

## 🗂️ Project layout

```text
Phasor/
├── backend/
│   ├── app/
│   │   ├── core/dsa/        # Aho-Corasick, sliding window, ranker, 2-opt, FSM, rate limiter
│   │   ├── core/            # domain events, idempotency
│   │   ├── db/              # SQLAlchemy models, async session, Redis client
│   │   ├── modules/         # auth · assets · dispatch · ingestion · nlp · risk_ml · iot
│   │   ├── workers/         # Redis Streams ML worker
│   │   └── seed/            # dataset download, ETL, demo seeder
│   ├── alembic/versions/    # 0001 → 0003 schema migrations
│   └── tests/               # DSA, end-to-end, concurrency
├── data/{raw,processed}/    # public datasets + PHASOR-shaped outputs
├── docs/SYSTEM_DESIGN.md    # full architecture write-up
├── assets/                  # brand + animated README art
└── docker-compose.yml       # TimescaleDB · Redis · API · ML worker
```

## 🛣️ Roadmap

- [x] Modular-monolith backend, schema and migrations
- [x] DSA engines and ML risk worker with SHAP
- [x] IoT ingestion with hysteresis and WebSocket fan-out
- [x] Offline-first field sync with idempotency
- [ ] Control-room web dashboard
- [ ] Lineman PWA
- [ ] ESP32 firmware reference build

<img src="assets/readme/divider.svg" width="100%" alt="">

<div align="center">

<img src="assets/readme/logo-mark.svg" width="72" alt="PHASOR mark">

**PHASOR** · *Predict the fault before the blackout.*

Released under the [MIT License](LICENSE) · © 2026 Sarthak Tripathy

<a href="#top">↑ back to top</a>

</div>
