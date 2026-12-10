import time
import uuid
from dataclasses import asdict

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.events import DomainEvent, event_bus
from app.db.models import ModelRegistryRun
from app.db.redis_client import redis_manager
from app.db.session import get_db
from app.modules.auth.service import require_roles
from app.modules.iot.tsf_forecaster import get_forecaster
from app.modules.risk_ml.predictor import RiskPredictor
from app.modules.risk_ml.service import RiskScoringService, retrain_and_rescore

router = APIRouter(prefix="/risk", tags=["Risk Scoring & ML Benchmarks"])


@router.post("/score-batch", dependencies=[Depends(require_roles("DATA_ADMIN", "OPS_HEAD"))])
async def trigger_batch_risk_scoring(
    response: Response,
    subdivision_code: str | None = Query(default=None),
    async_mode: bool = Query(default=False),
) -> dict:
    if async_mode:
        response.status_code = status.HTTP_202_ACCEPTED
        stream_id = await event_bus.publish(
            DomainEvent(
                event_type="MANUAL_RESCORE",
                payload={"subdivision_code": subdivision_code},
            ),
            enqueue_async=True,
        )
        return {
            "status": "accepted_queued",
            "stream_job_id": stream_id,
            "subdivision_code": subdivision_code,
        }
    return await RiskScoringService.score_batch(subdivision_code=subdivision_code, trigger_source="MANUAL_RESCORE")


@router.post("/retrain")
async def trigger_retrain(
    response: Response,
    async_mode: bool = Query(default=True),
    _user: dict = Depends(require_roles("DATA_ADMIN", "OPS_HEAD")),
) -> dict:
    """Retrain on simulated fleet + field ground truth (dt_fault_history), then rescore the fleet."""
    if async_mode:
        response.status_code = status.HTTP_202_ACCEPTED
        stream_id = await redis_manager.enqueue_ml_job("WEEKLY_RETRAIN", {"reason": "manual"})
        return {"status": "accepted_queued", "stream_job_id": stream_id}
    return await retrain_and_rescore(trigger_source="MANUAL_RETRAIN")


@router.get("/model-card")
async def get_model_card() -> dict:
    if not RiskPredictor.bundle_exists():
        raise HTTPException(status_code=404, detail="No trained risk bundle yet; POST /risk/score-batch first")
    return (await run_in_threadpool(RiskPredictor.load_latest)).bundle["metrics"]


class FaultSignatureRequest(BaseModel):
    readings: dict[str, float]


@router.post("/fault-signature")
async def classify_fault_signature(body: FaultSignatureRequest) -> dict:
    """Phase-2: acoustic/vibration/thermal IoT snapshot -> 6-class fault signature (Smart Grid dataset model)."""
    if not RiskPredictor.bundle_exists():
        raise HTTPException(status_code=404, detail="No trained risk bundle yet")
    predictor = await run_in_threadpool(RiskPredictor.load_latest)
    return await run_in_threadpool(predictor.predict_fault_signature, body.readings)


@router.get("/benchmarks")
async def get_model_benchmarks(db: AsyncSession = Depends(get_db)) -> list[dict]:
    return await RiskScoringService.get_latest_benchmarks(db)


@router.get("/lift-curve")
async def get_latest_lift_curve(db: AsyncSession = Depends(get_db)) -> dict:
    run = (
        await db.execute(select(ModelRegistryRun).order_by(desc(ModelRegistryRun.trained_at)).limit(1))
    ).scalar_one_or_none()
    if run is None:
        return {"model_version": None, "lift_curve": []}
    return {
        "model_version": run.model_version,
        "recall_at_top_10_pct": run.recall_at_top_10_pct,
        "baseline_age_recall_at_10_pct": run.baseline_age_recall_at_10_pct,
        "lift_at_10_pct": run.lift_at_10_pct,
        "lift_curve": (run.metrics_json or {}).get("lift_curve", []),
    }


# ---------------------------------------------------------------------------- spec §6 transformer endpoints

transformers_router = APIRouter(prefix="/transformers", tags=["Risk Priority Queue & Evidence"])


async def _rebuild_queue_from_db(db: AsyncSession) -> list[dict]:
    rows = (
        await db.execute(
            text(
                """
                SELECT rp.dt_id::text AS dt_id, dt.dt_code, f.subdivision_code, rp.risk_score, rp.risk_tier,
                       rp.prob_30d, rp.estimated_days_to_failure AS days_to_failure, rp.hazard_ratio,
                       rp.anomaly_flag, rp.shap_drivers, rp.model_version, rp.scored_at
                FROM risk_predictions rp
                JOIN distribution_transformers dt ON dt.dt_id = rp.dt_id
                JOIN feeders f ON f.feeder_id = dt.feeder_id
                WHERE rp.is_latest = TRUE AND rp.risk_score IS NOT NULL
                """
            )
        )
    ).mappings().all()
    out = []
    for r in rows:
        drivers = [d for d in (r["shap_drivers"] or []) if (d.get("impact") or 0) > 0]
        out.append(
            {
                "dt_id": r["dt_id"],
                "dt_code": r["dt_code"],
                "subdivision_code": r["subdivision_code"],
                "risk_score": float(r["risk_score"]),
                "risk_tier": r["risk_tier"],
                "prob_30d": float(r["prob_30d"]),
                "days_to_failure": r["days_to_failure"],
                "hazard_ratio": r["hazard_ratio"],
                "anomaly_flag": bool(r["anomaly_flag"]),
                "top_driver": drivers[0]["label"] if drivers else None,
                "model_version": r["model_version"],
                "scored_at": r["scored_at"].isoformat() if r["scored_at"] else None,
            }
        )
    await redis_manager.sync_priority_queue(out, replace=True)
    return out


@transformers_router.get("/priority-queue")
async def get_priority_queue(
    limit: int = Query(default=20, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Top-K at-risk DTs via Redis ZREVRANGE on `phasor:priority_queue` (DB rebuild on cache miss)."""
    started = time.perf_counter()
    items = await redis_manager.get_priority_queue(limit, offset)
    source = "redis"
    if items is None:
        rebuilt = await _rebuild_queue_from_db(db)
        source = "db_rebuild"
        items = (await redis_manager.get_priority_queue(limit, offset)) if rebuilt else []
    return {
        "source": source,
        "count": len(items or []),
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "items": items or [],
    }


@transformers_router.get("/{dt_id}/evidence")
async def get_dt_evidence(dt_id: uuid.UUID, db: AsyncSession = Depends(get_db)) -> dict:
    """Glass-box evidence drawer: 72h load/temp series, TreeSHAP top-5, parsed NLP notes, anomaly flag."""
    pred = (
        await db.execute(
            text(
                """
                SELECT dt.dt_code, dt.rated_kva, dt.lat, dt.lon, f.subdivision_code,
                       rp.prediction_id, rp.model_version, rp.scored_at, rp.prob_30d, rp.prob_60d, rp.prob_90d,
                       rp.risk_score, rp.risk_tier, rp.hazard_ratio, rp.estimated_days_to_failure,
                       rp.anomaly_flag, rp.anomaly_score, rp.shap_drivers, rp.feature_snapshot
                FROM distribution_transformers dt
                JOIN feeders f ON f.feeder_id = dt.feeder_id
                LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
                WHERE dt.dt_id = :dt_id
                """
            ),
            {"dt_id": dt_id},
        )
    ).mappings().first()
    if pred is None:
        raise HTTPException(status_code=404, detail="Distribution transformer not found")
    series = (
        await db.execute(
            text(
                """
                WITH last_ts AS (SELECT MAX(ts) AS m FROM dt_loading_telemetry WHERE dt_id = :dt_id)
                SELECT ts, load_pct, oil_temp_c, ambient_temp_c, phase_unbalance_pct
                FROM dt_loading_telemetry, last_ts
                WHERE dt_id = :dt_id AND ts > last_ts.m - INTERVAL '72 hours'
                ORDER BY ts
                """
            ),
            {"dt_id": dt_id},
        )
    ).mappings().all()
    notes = (
        await db.execute(
            text(
                """
                SELECT ml.log_id, ml.logged_at, ml.source, ml.raw_work_note, ps.fault_category,
                       ps.nlp_severity_score, ps.detected_entities, ps.repeat_symptom_count_30d,
                       ps.parse_stage, ps.semantic_category, ps.semantic_confidence
                FROM maintenance_logs ml
                LEFT JOIN parsed_maintenance_signals ps ON ps.log_id = ml.log_id
                WHERE ml.dt_id = :dt_id
                ORDER BY ml.logged_at DESC
                LIMIT 15
                """
            ),
            {"dt_id": dt_id},
        )
    ).mappings().all()
    return {
        "dt_id": str(dt_id),
        "dt_code": pred["dt_code"],
        "rated_kva": pred["rated_kva"],
        "subdivision_code": pred["subdivision_code"],
        "scored": pred["prediction_id"] is not None,
        "model_version": pred["model_version"],
        "scored_at": pred["scored_at"],
        "risk_score": pred["risk_score"],
        "risk_tier": pred["risk_tier"],
        "failure_probability": {"30d": pred["prob_30d"], "60d": pred["prob_60d"], "90d": pred["prob_90d"]},
        "hazard_ratio": pred["hazard_ratio"],
        "estimated_days_to_failure": pred["estimated_days_to_failure"],
        "anomaly_flag": pred["anomaly_flag"],
        "anomaly_score": pred["anomaly_score"],
        "shap_explanations": pred["shap_drivers"] or [],
        "feature_snapshot": pred["feature_snapshot"] or {},
        "telemetry_72h": [dict(r) for r in series],
        "nlp_notes": [dict(r) for r in notes],
    }


@transformers_router.get("/{dt_id}/oil-temp-forecast")
async def get_oil_temp_forecast(
    dt_id: uuid.UUID,
    horizon_hours: int = Query(default=72, ge=24, le=72),
    breach_c: float = Query(default=95.0, ge=60.0, le=140.0),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Phase-2 (spec §4.4): 24–72 h top-oil temperature trajectory + thermal breach ETA."""
    rows = (
        await db.execute(
            text(
                """
                SELECT ts, oil_temp_c, load_pct, ambient_temp_c FROM dt_loading_telemetry
                WHERE dt_id = :dt_id AND sensor_fault_flag = FALSE AND oil_temp_c IS NOT NULL
                  AND ts > (SELECT MAX(ts) FROM dt_loading_telemetry WHERE dt_id = :dt_id) - INTERVAL '30 days'
                ORDER BY ts
                """
            ),
            {"dt_id": dt_id},
        )
    ).mappings().all()
    if not rows:
        raise HTTPException(status_code=404, detail="No oil-temperature telemetry for this transformer")
    hist = pd.DataFrame([dict(r) for r in rows])
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    try:
        res = get_forecaster("baseline").forecast(hist, horizon_hours, breach_c)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"dt_id": str(dt_id), **asdict(res)}
