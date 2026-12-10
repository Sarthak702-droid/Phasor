# PHASOR — AI, Machine Learning, Deep Learning & Agentic AI Master Build Specification

**Product:** PHASOR (*"Predict the fault before the blackout."*)  
**Scope:** Predictive Maintenance of Distribution Transformers (11 kV / 415 V) — Software-First SaaS MVP + Phase-2 IoT Ready  
**AI Stack Policy:** 100% Open-Source Models & Local/Self-Hostable Tooling  
**Audience:** AI Coding Agents (Cursor, Claude Code, Windsurf, Copilot, Antigravity) & Backend/ML Engineers

---

## 0. Mandatory Pre-Build Protocol for AI Coding Agents (Read First)

Before creating any file, installing any package, or modifying any code, the AI coding agent **MUST** execute this repository discovery protocol in full:

1. **Full Repository Root Inspection:**
   - List and inspect the entire directory tree starting from the project root folder.
   - Identify whether the repository is a monorepo (`frontend/`, `backend/`, `ml/`, `infra/`) or a single-service project, and note the exact language versions (Python, Node.js, Docker).
2. **Read Existing Configuration & Manifests:**
   - Read `README.md`, `pyproject.toml` / `requirements.txt`, `package.json`, `Dockerfile`, `docker-compose.yml`, `.env.example`, and any database migration files (`alembic/`, `prisma/`, `sql/`).
   - Inspect existing database clients (PostgreSQL, TimescaleDB, PostGIS, SQLite), cache clients (Redis), background workers (ARQ, Celery), and API routers (FastAPI, Express, Next.js API routes).
3. **Audit Existing Data, Models & Schemas:**
   - Inspect any existing `data/`, `datasets/`, `models/`, `scripts/`, or `notebooks/` folders to see what raw CSVs, trained weights, or ETL scripts already exist.
   - Check existing table schemas and API response contracts so new AI endpoints match the frontend's expected JSON shapes.
4. **Produce a Repository Gap Analysis Before Coding:**
   - Map every module in Sections 4, 5, and 6 against the existing codebase (`EXISTS — REUSE`, `PARTIAL — EXTEND`, or `MISSING — CREATE`).
   - **Zero-Breakage Rule:** Reuse existing DB pools, auth middleware, logging, and folder conventions. Never duplicate database connections, overwrite working UI routes, or hardcode credentials.
5. **Follow Diagrams Strictly:**
   - Once the repository structure is understood, build the AI/ML/DL/Agentic pipeline strictly in the phase order defined in Section 7, conforming to the System Architecture (Section 1), DFD Level 0 & Level 1 (Section 2), and LangGraph StateGraph (Section 5).

---

## 1. End-to-End AI System Architecture

PHASOR separates intelligence into three strict, non-overlapping layers so each technology solves only the problem where it performs best:

- **Deep Learning (Perception Layer):** Extracts structured fault signals from unstructured Hinglish/English maintenance notes (MVP) and forecasts high-frequency 15-minute oil temperature curves or inspects pole photos (Phase-2).
- **Machine Learning (Core Risk Engine):** Predicts 30–90 day failure probability, estimates time-to-failure on right-censored utility fleets, detects zero-day anomalies, and computes millisecond glass-box `TreeSHAP` explanations.
- **Agentic AI (Execution Layer):** Orchestrates multi-tool root-cause synthesis, SOP-grounded RAG checklist generation, weather/crew checks, and mandatory Human-in-the-Loop (HITL) dispatch approval with closed-loop ML retraining.

```mermaid
flowchart TB
    subgraph SRC["1. Data Ingestion Sources"]
        S1["1-Click Public Datasets (ETTm1 / Kaggle Faults)"]
        S2["Utility CSV & SCADA Uploads (Load + Work Notes)"]
        S3["Open-Meteo Weather API (Temp / Humidity)"]
        S4["Phase-2 ESP32 Pole IoT (MQTT 15-min Telemetry)"]
    end

    subgraph STORE["2. Storage & Feature Layer"]
        DB1[("PostgreSQL 16 + TimescaleDB + PostGIS")]
        DB2[("Redis 7 (Top-K Sorted Set + Pub/Sub)")]
        DB3[("pgvector Store (CEA / DISCOM / IEEE SOP Manuals)")]
    end

    subgraph DL["3. Deep Learning Perception Layer"]
        DL1["NLP Parser: spaCy EntityRuler + IndicBERTv2 / bge-small"]
        DL2["Phase-2 TSF: PatchTST / iTransformer (Oil Temp Forecast)"]
        DL3["Phase-2 Vision: YOLOv8-nano (Pole Inspection Photos)"]
    end

    subgraph ML["4. Core Machine Learning Risk Engine"]
        FE["Physics-Informed Feature Builder (IEEE C57.91 + Rolling Windows)"]
        M1["LightGBM / CatBoost / RUSBoost (30-90d Risk Score)"]
        M2["Lifelines Cox PH Survival Model (Days-to-Failure)"]
        M3["PyOD Isolation Forest (Zero-Day Anomaly Flag)"]
        SHAP["TreeSHAP Explainer (Top-5 Feature Attributions)"]
    end

    subgraph AGENT["5. Agentic AI Orchestrator (LangGraph StateGraph)"]
        A1["Node 1: Diagnostic Triage Agent"]
        A2["Node 2: SOP & Manual RAG Planner Agent"]
        A3["Node 3: Dispatch & Weather Coordinator Agent"]
        A4["Node 4: HITL Approval Gate (interrupt_before)"]
        A5["Node 5: Dispatch Executor & Closed-Loop Verifier"]
    end

    subgraph APP["6. Application & Field Interfaces"]
        API["FastAPI Modular Monolith + ARQ Async Workers"]
        UI1["PHASOR Command Console (Sub-Division Engineer)"]
        UI2["Field Lineman Checklist & Verification App"]
    end

    S1 & S2 & S3 & S4 --> API
    API --> DB1
    DB1 --> DL1
    DB1 --> DL2
    UI2 --> DL3
    DL1 & DL2 & DL3 --> FE
    DB1 --> FE
    FE --> M1 & M2 & M3
    M1 --> SHAP
    M1 & M2 & M3 & SHAP --> DB1
    M1 --> DB2
    DB1 & DB2 --> A1
    A1 --> A2
    DB3 --> A2
    A2 --> A3
    S3 --> A3
    A3 --> A4
    A4 -->|"SDE 1-Click Approve / Edit"| A5
    A5 --> UI2
    UI2 -->|"Ground-Truth Field Outcome"| DB1
    DB1 & DB2 --> UI1
    UI1 -->|"Approve / Reject Decision"| A4
```

---

## 2. Data Flow Diagrams (DFD Level 0 & DFD Level 1)

### 2.1 DFD Level 0 — System Context Diagram

```mermaid
flowchart LR
    SDE["Sub-Division Engineer (SDE)"]
    LINE["Field Lineman"]
    SCADA["DISCOM SCADA / CSV Exports"]
    WEATHER["Open-Meteo Weather API"]
    IOT["Phase-2 ESP32 Pole Node"]

    SYS(("0.0 PHASOR AI Predictive Maintenance System"))

    SCADA -->|"Load logs, asset master, Hinglish work notes"| SYS
    WEATHER -->|"Historical & 72-hr weather forecast"| SYS
    IOT -->|"15-min V/I/Oil-Temp/Vibration MQTT stream"| SYS

    SYS -->|"Ranked Top-K risk queue, SHAP drivers, SOP dispatch draft"| SDE
    SDE -->|"1-click Approve / Edit / Reject decision"| SYS

    SYS -->|"Approved work order, safety checklist, spare parts list"| LINE
    LINE -->|"Inspection outcome, root-cause label, pole photo"| SYS
```

### 2.2 DFD Level 1 — Detailed AI, ML, DL & Agentic Data Flow

```mermaid
flowchart TB
    EXT1["CSV / SCADA / Open-Meteo / ESP32"]
    EXT2["Sub-Division Engineer (UI)"]
    EXT3["Field Lineman (Mobile / WhatsApp)"]

    P1["P1.0 Data Ingestion & Validation"]
    P2["P2.0 DL NLP Log Parser (spaCy + IndicBERTv2)"]
    P3["P3.0 Physics-Informed Feature Engineering"]
    P4["P4.0 ML Risk, Survival & Anomaly Scoring"]
    P5["P5.0 TreeSHAP Explainability & Top-K Ranking"]
    P6["P6.0 LangGraph Agentic SOP Planner & HITL Gate"]
    P7["P7.0 Closed-Loop Field Verification & Weekly Retrain"]

    D1[("D1: TimescaleDB Telemetry & Assets")]
    D2[("D2: Parsed Logs & Feature Store")]
    D3[("D3: Redis Priority Queue (ZSET)")]
    D4[("D4: pgvector SOP Manuals")]
    D5[("D5: LangGraph Checkpoints & Audit Trail")]

    EXT1 -->|"Raw telemetry, weather, raw notes"| P1
    P1 -->|"Validated idempotent rows"| D1
    D1 -->|"Unstructured Hinglish/English notes"| P2
    P2 -->|"Fault taxonomy + severity scores"| D2
    D1 & D2 -->|"Time-series + weather + NLP scores"| P3
    P3 -->|"IEEE C57.91 AF(t) + rolling feature vectors"| D2
    D2 -->|"Feature matrix X"| P4
    P4 -->|"Risk prob, hazard ratio, anomaly flag"| P5
    P5 -->|"Top-5 SHAP JSON + risk score"| D1
    P5 -->|"ZADD risk_score dt_id"| D3

    D1 & D3 -->|"Critical DT context"| P6
    D4 -->|"Retrieved CEA/IEEE SOP chunks"| P6
    P6 <-->|"Pause / Resume state"| D5
    P6 -->|"Proposed work order & evidence"| EXT2
    EXT2 -->|"Approve / Edit / Reject"| P6
    P6 -->|"Approved checklist & spares"| EXT3

    EXT3 -->|"Verified fault / false alarm feedback"| P7
    P7 -->|"Clean ground-truth labels"| D1
    P7 -->|"Trigger weekly model retrain"| P4
```

---

## 3. Data Sourcing & Ingestion Blueprint

### 3.1 Verified 1-Click Datasets & External Feeds

The AI coding agent must build repeatable ingestion scripts in `ingestion/` supporting both **live utility CSV uploads** and **1-click public benchmark datasets** for immediate hackathon training and demo seeding:

| Dataset / Source | Direct Access URL | Format & Volume | Primary Role in PHASOR | Target Table(s) |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face ETTm1 / ETTh1** (`dunzane/time-series-dataset`) | `https://huggingface.co/datasets/dunzane/time-series-dataset` | CSV, 69.7k 15-min rows + 17.4k hourly rows (no login) | Load (`HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`) + Oil Temp (`OT`) for ML risk & Phase-2 `PatchTST` | `dt_telemetry` |
| **Kaggle IoT Relay Fault Monitoring** | `https://www.kaggle.com/datasets/colabsss/iot-relay-fault-monitoring-dataset/data` | `sensor_dataset.csv` + `text_dataset.csv` (`Maintenance_Log`) | Training & evaluating `spaCy` + `IndicBERTv2` NLP log parser + fused text/sensor risk model | `maintenance_logs`, `dt_telemetry` |
| **Kaggle Smart Grid Transformer Faults** | `https://www.kaggle.com/datasets/programmer3/transformer-fault-dataset` | 3.89 MB CSV, 9,076 rows, 48 features, 6 fault classes | Multi-class fault classification & `LightGBM` / `RUSBoost` feature benchmarking | `dt_fault_history` |
| **Kaggle 11 kV / 0.4 kV Delta-Star Fault Simulation** | `https://www.kaggle.com/datasets/mdtanvirulhaque/power-line-fault-simulation-data` | CSV, 50 Hz 3-phase voltage/current fault waveforms | Phase imbalance & neutral drift threshold calibration | `dt_telemetry` |
| **Kaggle Power System Faults** | `https://www.kaggle.com/datasets/ziya07/power-system-faults-dataset/versions/1` | CSV with GPS, Weather, Maintenance Status, Downtime | PostGIS spatial mapping + Cox PH survival time-to-failure calibration | `dt_assets`, `dt_fault_history` |
| **Open-Meteo Weather API** | `https://open-meteo.com/en/docs/historical-weather-api` | Free REST JSON (CC BY 4.0, zero API key) | Ambient temperature, relative humidity, and 72-hr heatwave/storm forecast per feeder GPS | `weather_readings` |

### 3.2 Ingestion & Storage Rules

1. **Idempotent Time-Series Upsert:** Every telemetry table uses composite primary key `(dt_id, ts)` with PostgreSQL `ON CONFLICT (dt_id, ts) DO NOTHING` so duplicate CSV uploads or MQTT retries never corrupt aggregations.
2. **TimescaleDB Hypertables:** Convert `dt_telemetry` into a hypertable partitioned into **7-day chunks** (`chunk_time_interval => INTERVAL '7 days'`) with an index on `(dt_id, ts DESC)`.
3. **Spatial Indexing:** Store transformer coordinates as `GEOGRAPHY(POINT, 4326)` in `dt_assets` with a PostGIS `GiST` index to support feeder-level clustering and nearest-crew lookup.
4. **Data Validation (`Pydantic v2`):** Validate numeric bounds (e.g., oil temperature `-10°C` to `150°C`, load `%` `>= 0`), standardize timestamps to UTC, and log rejected rows to an ingestion audit table rather than crashing batch jobs.

---

## 4. Model-by-Model Technical Specification

### 4.1 Deep Learning NLP Pipeline (`nlp_parser/`) — MVP Core

- **Purpose:** Convert unstructured Hinglish/English lineman work notes (e.g., *"HT bushing se oil tapak raha"*, *"loud humming at night"*, *"DO fuse 3rd time blown"*) into structured numeric risk features.
- **Models:**
  - **Stage 1 (Fast Rule Extraction):** `spaCy` `EntityRuler` (Aho-Corasick / Trie pattern matcher) for deterministic utility terms (`bushing`, `oil leak`, `silica gel`, `DO fuse`, `humming`, `sparking`, `neutral burnt`, `tap changer`).
  - **Stage 2 (Semantic Embedding & Fault Classification):** `ai4bharat/IndicBERTv2-MLM-only` (for Hinglish/Indic code-mixed notes) or `BAAI/bge-small-en-v1.5` (ultra-fast CPU fallback, 33M params).
- **Input:** `note_text: str`, `dt_id: str`, `reported_at: datetime`.
- **Output (written to `parsed_maintenance_signals`):**
  - `detected_entities: list[str]`
  - `fault_category: Literal["OIL_LEAK", "BUSHING_FAULT", "THERMAL_OVERLOAD", "INSULATION_STRESS", "FUSE_TRIP", "ROUTINE_OK"]`
  - `nlp_severity_score: float` (`0.0` to `1.0`)
  - `repeat_symptom_count_30d: int`

### 4.2 Physics-Informed Feature Engineering (`risk_engine/features.py`) — MVP Core

Raw SCADA numbers have low direct predictive power until transformed using transformer thermal physics (IEEE C57.91) and multi-horizon rolling aggregations:

| Feature Group | Exact Formula / Computation | Engineering Rationale |
| :--- | :--- | :--- |
| **IEEE C57.91 Thermal Aging Factor** | $AF(t) = \exp\left(\frac{15000}{383} - \frac{15000}{\Theta_H(t) + 273}\right)$ integrated over 30d/90d | Quantifies cumulative paper insulation life consumed by hot-spot temperature $\Theta_H(t)$ |
| **Multi-Window Load Stress** | Rolling `mean`, `p95`, `max`, and `hours_above_85pct_kva` over `7d`, `14d`, `30d`, `90d` | Captures sustained overloading vs. harmless brief spikes |
| **3-Phase Unbalance Index** | $\frac{\max(I_R, I_Y, I_B) - \min(I_R, I_Y, I_B)}{\text{mean}(I_R, I_Y, I_B)}$ | High phase unbalance causes neutral overheating and winding burnouts |
| **Weather-Load Interaction** | `ambient_temp_c * peak_load_pct` and `humidity_pct * bushing_fault_flag` | Summer heatwaves reduce oil cooling efficiency; humidity accelerates bushing flashover |
| **NLP & Maintenance Recency** | `nlp_severity_score`, `repeat_symptom_count_30d`, `days_since_last_pm`, `age_years` | Connects human field observations directly into the tabular risk model |

### 4.3 Core Machine Learning Risk, Survival & Anomaly Engine (`risk_engine/`) — MVP Core

1. **Primary Failure Risk Classifier — `LightGBM` (with `CatBoost` / `RUSBoost` option for severe class imbalance):**
   - **Target:** Binary probability of transformer failure within next 30–90 days (`failure_prob_30d` scaled to `risk_score: 0–100`).
   - **Why:** Proven superior on tabular utility datasets (up to `0.97 AUC` and `64%` fewer false alarms than threshold rules), sub-10ms CPU inference, native handling of missing SCADA readings.
   - **Risk Tiers:** `0–39: HEALTHY`, `40–64: WATCH`, `65–84: HIGH_RISK`, `85–100: CRITICAL`.
2. **Survival Analysis Model — `Lifelines` Cox Proportional Hazards (`CoxPHFitter`):**
   - **Formula:** $h(t \mid X) = h_0(t) \cdot \exp(\beta^T X)$
   - **Target:** `hazard_ratio: float` and `estimated_days_to_failure: int` (median remaining survival horizon).
   - **Why:** Correctly models **right-censored** transformers (units currently operating without failure) rather than treating them as permanent negatives.
3. **Zero-Day Anomaly Detector — `PyOD` Isolation Forest (`IForest`):**
   - **Target:** `anomaly_flag: bool`, `anomaly_score: float`.
   - **Why:** Flags unseen electrical/thermal drift weeks ahead even when no historical failure label exists for that fault signature.
4. **Glass-Box Explainability — `TreeSHAP` (`shap.TreeExplainer`):**
   - **Target:** Top-5 feature contributions per transformer stored as JSON in `dt_risk_snapshots.shap_explanations` (e.g., `[{"feature": "overload_hours_14d", "impact": 0.31, "value": "42 hrs", "label": "Sustained Peak Overload"}]`).
   - **Queue Sync:** Immediately push `(dt_id, risk_score)` to Redis Sorted Set `phasor:priority_queue` via `ZADD` for $O(\log N)$ Top-K dashboard reads.

### 4.4 Phase-2 Deep Learning Modules (Scaffold Interfaces Now, Activate with IoT)

- **Multivariate Oil Temperature Forecaster (`iot_gateway/tsf_forecaster.py`):**
  - **Model:** `PatchTST` or `iTransformer` (via `neuralforecast` or PyTorch) trained on 15-min `ETTm1` + Phase-2 ESP32 (`PZEM-004T` + `DS18B20`) streams.
  - **Output:** 24–72 hour ahead `predicted_oil_temp_c` trajectory and `thermal_breach_eta_hours`.
- **Field Inspection Vision Model (`vision_inspector/detector.py`):**
  - **Model:** `YOLOv8-nano` (`ultralytics`, CPU-friendly).
  - **Output:** Bounding boxes & confidence scores for `oil_leak_streak`, `cracked_bushing`, `pink_silica_gel`, `rust_corrosion`.

---

## 5. Agentic AI Workflow Specification (`agent_orchestrator/`)

PHASOR uses **LangGraph (`StateGraph`)** backed by a **PostgreSQL Checkpointer (`PostgresSaver`)** and a local/open-source LLM (`Qwen2.5-3B-Instruct` via `Ollama`, or configurable OpenAI-compatible endpoint via `.env`).

### 5.1 LangGraph StateGraph Diagram

```mermaid
flowchart TD
    START(["Trigger: Critical DT (Risk >= 75) or SDE Clicks Triage"])
    N1["Node 1: diagnostic_triage_agent (Synthesize ML + SHAP + NLP)"]
    N2["Node 2: sop_rag_planner_agent (Query pgvector CEA/IEEE Manuals)"]
    N3["Node 3: dispatch_coordinator_agent (Check Crew, Spares & Open-Meteo)"]
    GATE{"Node 4: HITL Interrupt Gate (interrupt_before dispatch_executor)"}
    N5["Node 5: dispatch_executor_agent (Create Ticket & Notify Lineman)"]
    N6["Node 6: closed_loop_verifier (Parse Field Report & Write Retrain Label)"]
    REJ(["End: Log Rejection Reason to Audit Trail"])
    DONE(["End: Ticket Closed & Model Feedback Saved"])

    START --> N1
    N1 --> N2
    N2 --> N3
    N3 --> GATE
    GATE -->|"SDE: approve / edit"| N5
    GATE -->|"SDE: reject"| REJ
    N5 -->|"Lineman Submits Inspection"| N6
    N6 --> DONE
```

### 5.2 Shared Graph State Schema (`agent_orchestrator/state.py`)

```python
from typing import TypedDict, Literal, Optional, List, Dict, Any

class PhasorAgentState(TypedDict):
    thread_id: str
    dt_id: str
    risk_score: float
    risk_tier: str
    estimated_days_to_failure: Optional[int]
    anomaly_flag: bool
    shap_top_drivers: List[Dict[str, Any]]
    recent_nlp_signals: List[Dict[str, Any]]
    # Agent-generated artifacts
    diagnostic_brief: str
    sop_citations: List[str]
    inspection_checklist: List[str]
    required_spares: List[str]
    weather_window_status: str
    recommended_crew_id: Optional[str]
    # Human-in-the-Loop (HITL) control fields
    sde_decision: Optional[Literal["approve", "edit", "reject"]]
    sde_edits: Optional[Dict[str, Any]]
    sde_reviewer_id: Optional[str]
    # Execution & closed-loop verification
    work_order_id: Optional[str]
    lineman_feedback_text: Optional[str]
    verified_fault_label: Optional[int]
```

### 5.3 Mandatory Agent Tools & Safety Guardrails

| Agent Node | Bound Read/Write Tools | Strict Guardrail |
| :--- | :--- | :--- |
| `diagnostic_triage_agent` | `get_dt_risk_and_shap(dt_id)`, `get_recent_nlp_notes(dt_id)` | Must reference only retrieved SHAP features & log snippets; never invent readings. |
| `sop_rag_planner_agent` | `search_sop_manuals_pgvector(fault_type, kva_rating)` | Every checklist item and safety lockout step must cite a retrieved SOP chunk. |
| `dispatch_coordinator_agent` | `get_open_meteo_forecast(lat, lon)`, `get_available_crews(subdivision_id)` | Flags thunderstorm/heavy-rain hazard windows before proposing outage slot. |
| **HITL Gate (`interrupt_before`)** | LangGraph `compile(checkpointer=pg_saver, interrupt_before=["dispatch_executor"])` | **Hard Pause:** Zero work orders or lineman messages can fire without explicit SDE `approve`/`edit`. Every decision is logged to `agent_audit_logs`. |
| `closed_loop_verifier` | `save_ground_truth_label(dt_id, ticket_id, label)` | Writes verified field outcome (`1 = confirmed fault`, `0 = false alarm`) back to `dt_fault_history` for weekly `LightGBM` retraining. |

---

## 6. Target Modular Monolith Structure & API Contracts

Adapt these paths to match the existing repository layout discovered in Section 0:

```text
backend/
└── app/
    ├── main.py                         # FastAPI app entrypoint & lifespan hooks
    ├── core/
    │   ├── config.py                   # Pydantic Settings (.env)
    │   ├── database.py                 # Async SQLAlchemy + TimescaleDB + pgvector pool
    │   └── redis_client.py             # Redis 7 client (Priority Queue + Pub/Sub)
    └── modules/
        ├── ingestion/
        │   ├── router.py               # POST /api/v1/ingest/upload, /seed-demo
        │   ├── loaders.py              # ETTm1, Kaggle CSV, Open-Meteo connectors
        │   └── schemas.py              # Pydantic v2 telemetry & log validators
        ├── nlp_parser/
        │   ├── ruler.py                # spaCy EntityRuler Hinglish/utility rules
        │   ├── embedder.py             # IndicBERTv2 / bge-small-en-v1.5 inference
        │   └── service.py              # Parse & persist fault severity signals
        ├── risk_engine/
        │   ├── features.py             # IEEE C57.91 AF(t) + rolling window builder
        │   ├── trainer.py              # LightGBM + CoxPH + IsolationForest training
        │   ├── predictor.py            # Batch/single inference + TreeSHAP + Redis ZADD
        │   └── router.py               # GET /priority-queue, GET /{dt_id}/evidence
        ├── agent_orchestrator/
        │   ├── state.py                # PhasorAgentState TypedDict
        │   ├── tools.py                # DB, pgvector RAG, Weather, Crew tools
        │   ├── graph.py                # LangGraph StateGraph + interrupt_before
        │   └── router.py               # POST /agents/triage/{dt_id}, /workflows/{id}/decision
        ├── dispatch/
        │   ├── service.py              # Work order creation & lineman payload
        │   └── router.py               # POST /field/verify/{ticket_id}
        └── iot_gateway/                # Phase-2 MQTT subscriber + PatchTST stub
```

### Core REST API Endpoints

| Method & Path | Purpose | Key Payload / Response |
| :--- | :--- | :--- |
| `POST /api/v1/ingest/upload` | Upload SCADA CSV or maintenance notes CSV | Triggers validation → TimescaleDB upsert → ARQ scoring job |
| `GET /api/v1/transformers/priority-queue` | Fetch Top-K at-risk DTs from Redis `ZREVRANGE` | Ranked list with `dt_id`, `risk_score`, `risk_tier`, `days_to_failure`, `top_driver` |
| `GET /api/v1/transformers/{dt_id}/evidence` | Populate Glass-Box Evidence Drawer | 72-hr load/temp series, `TreeSHAP` top-5 array, parsed Hinglish NLP notes, `anomaly_flag` |
| `POST /api/v1/agents/triage/{dt_id}` | Start LangGraph agentic triage workflow | Runs Nodes 1–3, pauses at HITL gate, returns `thread_id`, brief, SOP checklist, spares, weather |
| `POST /api/v1/workflows/{thread_id}/decision` | Resume paused LangGraph workflow | Body: `{decision: "approve" \| "edit" \| "reject", edits?: {...}, reviewer_id}` |
| `POST /api/v1/field/verify/{ticket_id}` | Lineman closes inspection with ground-truth outcome | Body: `{fault_confirmed: bool, notes: str}` → runs Node 6 & logs retrain label |

---

## 7. Step-by-Step Build Execution Order & Verification Checklist

The AI coding agent must execute and verify each phase sequentially before moving to the next:

1. **Phase 0 — Repository Audit & Environment Sync**
   - Complete Section 0 discovery, confirm existing DB/Redis/frontend contracts, and add only missing Python dependencies (`lightgbm`, `lifelines`, `pyod`, `shap`, `spacy`, `sentence-transformers`, `langgraph`, `langgraph-checkpoint-postgres`, `pgvector`, `httpx`).
   - *Verification:* Existing app starts cleanly with zero broken imports or broken routes.
2. **Phase 1 — Database Schema, Hypertables & 1-Click Data Seeder**
   - Create migrations for `dt_assets`, `dt_telemetry` (TimescaleDB hypertable), `maintenance_logs`, `parsed_maintenance_signals`, `dt_risk_snapshots`, `sop_documents` (`pgvector`), `work_orders`, and `agent_audit_logs`.
   - Build `ingestion/loaders.py` to seed `ETTm1`, Kaggle maintenance logs, and Open-Meteo weather data.
   - *Verification:* Re-running ingestion twice produces identical row counts (idempotency check).
3. **Phase 2 — Deep Learning NLP Log Parser (`nlp_parser/`)**
   - Implement `spaCy` EntityRuler + `IndicBERTv2` / `bge-small-en-v1.5` pipeline and process seeded maintenance notes.
   - *Verification:* Unit test confirms Hinglish phrases like *"bushing se oil tapak raha"* return `fault_category == "OIL_LEAK"` and `nlp_severity_score >= 0.75`.
4. **Phase 3 — Physics Feature Store & Core ML Risk Engine (`risk_engine/`)**
   - Implement IEEE C57.91 $AF(t)$ and 7/14/30/90-day rolling aggregations in `features.py`.
   - Train and serialize `LightGBM`, `CoxPHFitter`, and `IForest`; implement `TreeSHAP` explainer and Redis `ZADD` priority sync.
   - *Verification:* `GET /api/v1/transformers/priority-queue` returns ranked DTs in under 50 ms, and `/evidence` returns valid non-empty SHAP attributions.
5. **Phase 4 — SOP Knowledge Base (`pgvector`) & LangGraph Agentic Orchestrator (`agent_orchestrator/`)**
   - Chunk and embed sample CEA/DISCOM/IEEE transformer maintenance SOPs into `sop_documents`.
   - Build `LangGraph` `StateGraph` with `PostgresSaver` and `interrupt_before=["dispatch_executor"]`.
   - *Verification:* Calling `POST /api/v1/agents/triage/{dt_id}` pauses before dispatch (zero work order created yet); calling `POST /api/v1/workflows/{thread_id}/decision` with `approve` resumes the graph, creates the work order, and writes an immutable row in `agent_audit_logs`.
6. **Phase 5 — Closed-Loop Field Verification & Retrain Hook**
   - Implement `POST /api/v1/field/verify/{ticket_id}` to save ground-truth labels and expose an ARQ background task for scheduled model retraining.
   - *Verification:* End-to-end smoke test passes from CSV upload → NLP parse → ML score + SHAP → Agent triage → SDE HITL approval → Lineman verification → Ground-truth label persisted.
