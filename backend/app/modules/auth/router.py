import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DistributionTransformer
from app.db.session import get_db
from app.modules.auth.service import AuditService, AuthService, require_current_user, require_roles

router = APIRouter(prefix="/auth", tags=["Auth & Audit Trail"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class IssueIoTTokenRequest(BaseModel):
    dt_id: uuid.UUID
    ttl_days: int = Field(default=30, ge=1, le=365)


@router.post("/login")
async def login(body: LoginRequest, db: AsyncSession = Depends(get_db)) -> dict:
    return await AuthService.login(db, body.username, body.password)


@router.get("/me")
async def get_me(user: dict = Depends(require_current_user)) -> dict:
    return user


@router.post("/iot-token")
async def issue_iot_device_token(
    body: IssueIoTTokenRequest,
    user: dict = Depends(require_roles("SUBDIV_ENGINEER", "DATA_ADMIN", "OPS_HEAD")),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Issue a per-DT scoped M2M Bearer token strictly restricted to WRITE telemetry on one iot_node_id."""
    dt = (
        await db.execute(select(DistributionTransformer).where(DistributionTransformer.dt_id == body.dt_id))
    ).scalar_one_or_none()
    if dt is None:
        raise HTTPException(status_code=404, detail="Distribution transformer not found")
    if not dt.iot_node_id:
        raise HTTPException(status_code=400, detail="Transformer is not paired with an IoT node yet")

    token = AuthService.issue_iot_device_token(
        dt_id=str(dt.dt_id),
        iot_node_id=dt.iot_node_id,
        ttl_seconds=body.ttl_days * 86400,
    )
    await AuditService.record(
        db,
        actor=user["username"],
        action="ISSUE_IOT_M2M_TOKEN",
        entity_type="distribution_transformer",
        entity_id=str(dt.dt_id),
        details={"iot_node_id": dt.iot_node_id, "ttl_days": body.ttl_days},
    )
    await db.commit()
    return {
        "access_token": token,
        "token_type": "bearer",
        "token_scope": "iot:telemetry:write",
        "dt_id": str(dt.dt_id),
        "iot_node_id": dt.iot_node_id,
    }


@router.get("/audit-logs", dependencies=[Depends(require_roles("DATA_ADMIN", "OPS_HEAD"))])
async def list_audit_logs(
    entity_type: str | None = Query(default=None),
    entity_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    return await AuditService.list_logs(db, entity_type=entity_type, entity_id=entity_id, limit=limit)
