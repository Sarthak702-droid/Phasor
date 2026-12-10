# PHASOR AI / ML / Agentic Layer

This document covers the implementation of `Phasor Ai Build Spec.md`. Everything lives inside the existing
FastAPI modular monolith: same Postgres (TimescaleDB + PostGIS + **pgvector**), same Redis and the same Redis-Streams
ML worker. Nothing was rewritten that already worked.

## Pipeline

```
lineman notes ──► NLP (spaCy EntityRuler → bge-small semantic fallback) ──► parsed_maintenance_signals
telemetry + weather + asset ──► compute_dt_features (IEEE C57.91 physics, 41 features, shared train/serve)
        ──► LightGBM 30/60/90d (Platt-calibrated) + CoxPH (days-to-failure) + IForest (anomaly) + TreeSHAP top-5
        ──► risk_predictions ──► Redis ZSET phasor:priority_queue (O(log N), ~5 ms reads)
risk ≥ 75 ──► LangGraph: triage → SOP RAG (pgvector) → dispatch plan ──⏸ SDE approve/edit/reject (HITL)
        ──► work order ──⏸ field verification ──► dt_fault_history label ──► weekly retrain
```

## Modules

| Area | Path |
|---|---|
| NLP taxonomy / rules / embeddings / classifier | `app/modules/nlp/{taxonomy,ruler,embedder,semantic_classifier,signals}.py` |
| Physics (IEEE C57.91 ageing, top-oil/hot-spot transient, unbalance) | `app/modules/risk_ml/physics.py` |
| Features (train = serve) | `app/modules/risk_ml/features.py` |
| Training fleet simulator, trainer, predictor | `app/modules/risk_ml/{training_data,trainer,predictor,calibration}.py` |
| SOP RAG (pgvector HNSW) | `app/modules/knowledge/sop_store.py`, corpus in `data/sop/*.md` |
| Agents (LangGraph + PostgresSaver + HITL) | `app/modules/agent_orchestrator/` |
| Oil-temperature forecast (Phase-2 scaffold, PatchTST gated) | `app/modules/iot/tsf_forecaster.py` |
| Vision inspector (Phase-2 scaffold, YOLOv8 gated) | `app/modules/vision_inspector/` |
| 1-click data loaders / bootstrap | `app/modules/ingestion/loaders.py` |
| Migration | `alembic/versions/0004_ai_ml_agentic_layer.py` |

## API (prefix `/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/nlp/signal` | Parse a note → category, severity, entities |
| GET | `/nlp/classifier-metrics` | Semantic classifier CV metrics |
| GET | `/transformers/priority-queue` | Ranked fleet from Redis |
| GET | `/transformers/{dt_id}/evidence` | 72 h telemetry, SHAP top-5, NLP notes, anomaly |
| GET | `/transformers/{dt_id}/oil-temp-forecast` | 72 h top-oil forecast + breach ETA |
| POST | `/risk/retrain` | Retrain + rescore (`async_mode` queues to the worker) |
| GET | `/risk/model-card` | Holdout metrics, lift curve, Cox coefficients |
| POST | `/risk/fault-signature` | Smart-Grid fault-class classifier |
| POST | `/knowledge/sop/ingest`, GET `/knowledge/sop/search` | SOP corpus index / search |
| POST | `/agents/triage/{dt_id}`, POST `/agents/auto-triage` | Start agent workflows |
| GET | `/workflows`, `/workflows/{thread_id}` | Workflow state + audit |
| POST | `/workflows/{thread_id}/decision` | SDE `approve` / `edit` / `reject` |
| POST | `/field/verify/{ticket_id}` | Close the loop with a ground-truth label |
| POST | `/vision/inspect/{photo_id}` | 503 until ultralytics + weights are installed |

## Running

```bash
cd backend
uv pip install torch --index-url https://download.pytorch.org/whl/cpu && uv pip install -e ".[dev]"
alembic upgrade head
python -m app.modules.ingestion.loaders          # weather → SOP index → NLP → train (if needed) → score → Redis
python -m app.modules.risk_ml.trainer            # force a retrain
python scripts/smoke_agent_e2e.py                # triage → approve → work order → field verify
pytest -q
```

Optional local LLM for the agent narration: `ollama pull qwen2.5:3b-instruct` (or set `LLM_MODEL=qwen3:4b`).
With `LLM_PROVIDER=none` or no server running, the agents fall back to deterministic templates, and safety is unchanged.

## Local CI/CD (when hosted CI / CodeRabbit is rate-limited)

```bash
scripts/ci_local.sh            # lint → compile → infra → migrations → pytest → bootstrap idempotency
scripts/ci_local.sh --smoke    # + agent HITL end-to-end smoke
scripts/ci_local.sh --deploy   # + docker compose build/up, health gate, in-container scoring smoke
```

## Access control

* Every router except `/auth/login` requires a human Bearer token (`POST /api/v1/auth/login`); anonymous calls get 401.
* `POST /iot/telemetry` requires the per-node ESP32 M2M token; the dashboard WebSocket takes `?token=` and is
  limited to the caller's sub-division.
* Roles: triage / HITL decisions / work-order create+cancel → `SUBDIV_ENGINEER` (own sub-division) or `OPS_HEAD`;
  field sync / photos / `/field/verify` → assigned crew's `FIELD_LINEMAN`, SDE or `OPS_HEAD`; score-batch, retrain,
  SOP ingest, auto-triage, audit logs → `OPS_HEAD` / `DATA_ADMIN`.
* Reviewer / verifier / acknowledging-actor identities come from the token, never from the request body.
* `AUTH_TOKEN_SECRET` (≥ 32 chars) and `REDIS_PASSWORD` must be set in a git-ignored `.env`; the app refuses to start
  outside development without a strong secret. Postgres and Redis are published on 127.0.0.1 only.

## Model results (holdout, `GET /risk/model-card`)

| Metric | Value |
|---|---|
| 30-day ROC-AUC / PR-AUC / Brier | 0.960 / 0.762 / 0.034 (oracle on the true hazard: 0.980) |
| 90-day ROC-AUC | 0.934 |
| Recall in the top 10 % of the queue | 0.766 vs 0.106 for an age-based ranking (7.2× lift) |
| False alarms vs threshold rule at equal recall | −72 % |
| Cox concordance | 0.895 |
| IForest: failure-rate lift among flagged units | 8.3× |
| NLP semantic classifier (5-fold macro-F1) | 0.92 |

## Honest caveats

* **The risk labels are simulated.** No public dataset of DT failures exists. The training fleet is built from
  real signals (ETTm1 load shapes, Open-Meteo Bhubaneswar weather, Kaggle Smart-Grid fault classes and relay
  incident text, Hinglish notes parsed by the real NLP parser), but the outcomes come from a Weibull hazard model
  driven by the IEEE C57.91 ageing physics. The metrics above therefore measure whether the model recovers that
  physics, not whether it matches field reality. Every field verification writes a label into `dt_fault_history`
  with weight 5, and the weekly retrain moves the model toward the real DISCOM data.
* The Smart-Grid fault-signature data is almost perfectly separable (AUC 0.9999), so treat that classifier as a demo.
* The unbalance threshold comes from instantaneous waveform simulations (AUC 0.75) and is informational only.
* `data/sop/*.md` are **sample SOPs** written for this build, not DISCOM or CEA regulation text. Replace them with
  the utility's own manuals and re-run `POST /knowledge/sop/ingest`.
* The LLM never selects a safety step or a number: lockout and restoration steps are always injected
  deterministically, numbers in the LLM output must appear in the evidence, and checklist steps must cite retrieved SOP IDs.
