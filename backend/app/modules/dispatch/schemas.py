from datetime import datetime
from typing import Any
import uuid

from pydantic import BaseModel, Field


class QueueItemOut(BaseModel):
    live_rank: int
    dt_id: uuid.UUID
    dt_code: str
    subdivision_code: str
    feeder_code: str
    feeder_name: str
    rated_kva: int
    winding_type: str
    prob_30d: float
    prob_60d: float
    prob_90d: float
    rul_days_p50: float | None = None
    risk_band: str
    composite_priority_score: float
    latest_load_pct: float
    phase_unbalance_pct: float
    top_fault_tag: str | None = None
    est_avoided_cost_inr: float
    iot_node_id: str | None = None
    iot_live: bool = False
    iot_status_label: str
    active_order_id: uuid.UUID | None = None
    active_order_status: str | None = None


class DispatchCreateRequest(BaseModel):
    dt_id: uuid.UUID
    assigned_crew_id: uuid.UUID
    dispatched_by: str = Field(default="AE-BBSR-East", max_length=80)
    custom_checklist: list[dict[str, Any]] | None = None


class WorkOrderCancelRequest(BaseModel):
    reason: str = Field(default="Cancelled by sub-division engineer", max_length=255)
    actor: str = Field(default="AE-BBSR-East", max_length=80)


class WorkOrderOut(BaseModel):
    order_id: uuid.UUID
    dt_id: uuid.UUID
    dt_code: str | None = None
    assigned_crew_id: uuid.UUID | None = None
    priority_rank: int
    status: str
    checklist_items: list[dict[str, Any]]
    recommended_spares: list[str]
    field_outcome: str | None = None
    lineman_notes: str | None = None
    dispatched_at: datetime | None = None
    closed_at: datetime | None = None
    version: int
    notifications: list[dict[str, Any]] = Field(default_factory=list)


class FieldSyncRequest(BaseModel):
    order_id: uuid.UUID
    target_status: str = Field(..., pattern="^(IN_PROGRESS|VERIFIED_CLOSED|FALSE_ALARM_CLOSED)$")
    checklist_items: list[dict[str, Any]] | None = None
    field_outcome: str | None = Field(
        default=None, pattern="^(FAULT_FOUND|PREVENTED|FALSE_ALARM|ESCALATED)$"
    )
    lineman_notes: str | None = Field(default=None, max_length=2000)
    lineman_voice_lang: str | None = Field(default="hinglish", max_length=12)
    photo_urls: list[str] = Field(default_factory=list)
    expected_version: int | None = None


class BatchFieldSyncItem(BaseModel):
    client_mutation_id: str = Field(..., min_length=4, max_length=128)
    payload: FieldSyncRequest


class BatchFieldSyncRequest(BaseModel):
    items: list[BatchFieldSyncItem] = Field(..., min_length=1, max_length=50)


class RouteOptimizeRequest(BaseModel):
    subdivision_code: str = Field(default="BBSR-EAST")
    top_k: int = Field(default=5, ge=2, le=20)
    crew_lat: float | None = None
    crew_lon: float | None = None
