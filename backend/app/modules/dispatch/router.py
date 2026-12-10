import uuid

from fastapi import APIRouter, Depends, File, Form, Header, Query, Response, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.modules.auth.service import require_roles
from app.modules.dispatch.schemas import (
    BatchFieldSyncRequest,
    DispatchCreateRequest,
    FieldSyncRequest,
    RouteOptimizeRequest,
    WorkOrderCancelRequest,
    WorkOrderOut,
)
from app.modules.dispatch.service import DispatchService

router = APIRouter(prefix="/dispatch", tags=["Dispatch Queue & Field Sync"])


@router.get("/queue")
async def get_ranked_queue(
    subdivision_code: str = Query(default="BBSR-EAST"),
    risk_band: str | None = Query(default=None),
    feeder_code: str | None = Query(default=None),
    min_kva: int | None = Query(default=None),
    iot_only: bool = Query(default=False),
    q: str | None = Query(default=None),
    horizon: str = Query(default="30d", pattern="^(30d|60d|90d)$"),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.get_ranked_queue(
        db=db,
        subdivision_code=subdivision_code,
        risk_band=risk_band,
        feeder_code=feeder_code,
        min_kva=min_kva,
        iot_only=iot_only,
        search_q=q,
        horizon=horizon,
        limit=limit,
    )


@router.get("/transformers/{dt_id}/drawer")
async def get_dt_diagnostic_drawer(
    dt_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.get_dt_drawer(db, dt_id)


@router.get("/transformers/{dt_id}/crew-brief")
async def get_localized_crew_brief(
    dt_id: uuid.UUID,
    lang: str = Query(default="en", pattern="^(en|hi|or)$"),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.get_localized_crew_brief(db, dt_id, lang=lang)


@router.post("/work-orders", response_model=WorkOrderOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_roles("SUBDIV_ENGINEER", "OPS_HEAD"))])
async def dispatch_crew(
    body: DispatchCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    return await DispatchService.dispatch_crew(db, body)


@router.get("/work-orders")
async def list_work_orders(
    subdivision_code: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    crew_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    return await DispatchService.list_work_orders(db, subdivision_code, status_filter, crew_id, limit)


@router.get("/work-orders/{order_id}")
async def get_work_order_detail(
    order_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.get_work_order_detail(db, order_id)


@router.post("/work-orders/{order_id}/cancel", dependencies=[Depends(require_roles("SUBDIV_ENGINEER", "OPS_HEAD"))])
async def cancel_work_order(
    order_id: uuid.UUID,
    body: WorkOrderCancelRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.cancel_work_order(db, order_id, body.reason, body.actor)


@router.get("/field/crew/{crew_id}/assignments")
async def get_crew_pwa_assignments(
    crew_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.get_crew_pwa_assignments(db, crew_id)


@router.post("/field/sync", dependencies=[Depends(require_roles("FIELD_LINEMAN", "SUBDIV_ENGINEER", "OPS_HEAD"))])
async def sync_field_work_order(
    body: FieldSyncRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: AsyncSession = Depends(get_db),
) -> dict:
    code, payload = await DispatchService.sync_field_work_order(db, body, idempotency_key)
    response.status_code = code
    return payload


@router.post("/field/sync-batch", dependencies=[Depends(require_roles("FIELD_LINEMAN", "SUBDIV_ENGINEER", "OPS_HEAD"))])
async def sync_field_batch(
    body: BatchFieldSyncRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.sync_field_batch(db, body)


@router.post("/field/photos", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_roles("FIELD_LINEMAN", "SUBDIV_ENGINEER", "OPS_HEAD"))])
async def upload_field_photo(
    order_id: uuid.UUID = Form(...),
    caption: str | None = Form(default=None),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.upload_work_order_photo(db, order_id, file, caption)


@router.get("/field/photos/{photo_id}")
async def download_field_photo(
    photo_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    return await DispatchService.get_photo_response(db, photo_id)


@router.post("/route-optimize")
async def optimize_crew_route(
    body: RouteOptimizeRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await DispatchService.optimize_crew_route(
        db=db,
        subdivision_code=body.subdivision_code,
        top_k=body.top_k,
        crew_lat=body.crew_lat,
        crew_lon=body.crew_lon,
    )


@router.get("/analytics/roi")
async def get_executive_roi(db: AsyncSession = Depends(get_db)) -> dict:
    return await DispatchService.get_executive_roi(db)


@router.get("/analytics/subdivisions")
async def get_subdivision_heatmap(db: AsyncSession = Depends(get_db)) -> list[dict]:
    return await DispatchService.get_subdivision_heatmap(db)
