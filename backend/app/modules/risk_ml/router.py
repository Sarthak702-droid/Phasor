from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.events import DomainEvent, event_bus
from app.db.models import ModelRegistryRun
from app.db.session import get_db
from app.modules.risk_ml.service import RiskScoringService

router = APIRouter(prefix="/risk", tags=["Risk Scoring & ML Benchmarks"])


@router.post("/score-batch")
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
