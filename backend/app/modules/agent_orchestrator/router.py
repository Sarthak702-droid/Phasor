import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.modules.agent_orchestrator.service import agent_orchestrator
from app.modules.auth.service import require_current_user, require_roles

# Every route needs an authenticated human (IoT M2M tokens are rejected by require_current_user).
router = APIRouter(tags=["Agentic AI Orchestrator (LangGraph + HITL)"], dependencies=[Depends(require_current_user)])

SDE_ROLES = ("SUBDIV_ENGINEER", "OPS_HEAD")
FLEET_ROLES = ("OPS_HEAD", "DATA_ADMIN")
VERIFIER_ROLES = ("FIELD_LINEMAN", "SUBDIV_ENGINEER", "OPS_HEAD")


class DecisionEdits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommended_crew_id: uuid.UUID | None = None
    inspection_checklist: list[Annotated[str, Field(min_length=3, max_length=500)]] | None = Field(default=None, min_length=1, max_length=40)
    required_spares: list[Annotated[str, Field(min_length=1, max_length=120)]] | None = Field(default=None, max_length=40)
    reason: str | None = Field(default=None, max_length=1000)


class DecisionRequest(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    # Deprecated/ignored: the reviewer is always the authenticated user (audit identity can't be spoofed).
    reviewer_id: str | None = Field(default=None, max_length=80)
    edits: DecisionEdits | None = None

    @model_validator(mode="after")
    def _edit_needs_payload(self) -> "DecisionRequest":
        if self.decision == "edit" and (self.edits is None or not self.edits.model_dump(exclude_none=True)):
            raise ValueError("decision 'edit' requires an 'edits' object")
        return self


class FieldVerifyRequest(BaseModel):
    fault_confirmed: bool
    notes: str = Field(default="", max_length=2000)
    # Deprecated/ignored: the verifier is always the authenticated user.
    verified_by: str | None = Field(default=None, max_length=80)


@router.post("/agents/triage/{dt_id}")
async def start_agent_triage(dt_id: uuid.UUID, user: dict[str, Any] = Depends(require_roles(*SDE_ROLES))) -> dict:
    """Runs Nodes 1–3 and pauses at the HITL gate (no work order is created)."""
    await agent_orchestrator.authorize_dt(str(dt_id), user)
    return await agent_orchestrator.start_triage(str(dt_id), trigger_source="SDE_MANUAL", actor=user["username"])


@router.post("/agents/auto-triage")
async def auto_triage(
    threshold: float | None = Query(default=None, ge=0, le=100),
    limit: int = Query(default=5, ge=1, le=50),
    _user: dict[str, Any] = Depends(require_roles(*FLEET_ROLES)),
) -> dict:
    return {"started": await agent_orchestrator.auto_triage(threshold, limit)}


@router.get("/workflows")
async def list_workflows(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    user: dict[str, Any] = Depends(require_current_user),
) -> list[dict]:
    # Sub-division staff only see their own sub-division's workflows.
    sub = None if user.get("role") in FLEET_ROLES else (user.get("subdivision_code") or "__none__")
    return await agent_orchestrator.list_workflows(status, limit, subdivision_code=sub)


@router.get("/workflows/{thread_id}")
async def get_workflow(thread_id: str, user: dict[str, Any] = Depends(require_current_user)) -> dict:
    if user.get("role") not in FLEET_ROLES:
        await agent_orchestrator.authorize_thread(thread_id, {**user, "role": "SUBDIV_ENGINEER"})
    return await agent_orchestrator.get_workflow(thread_id)


@router.post("/workflows/{thread_id}/decision")
async def decide_workflow(
    thread_id: str, body: DecisionRequest, user: dict[str, Any] = Depends(require_roles(*SDE_ROLES))
) -> dict:
    """Resume the paused graph: approve/edit creates the work order; reject ends with an audited reason."""
    await agent_orchestrator.authorize_thread(thread_id, user)
    edits = body.edits.model_dump(mode="json", exclude_none=True) if body.edits else None
    return await agent_orchestrator.decide(thread_id, body.decision, user["username"], edits)


@router.post("/field/verify/{ticket_id}")
async def field_verify(
    ticket_id: uuid.UUID, body: FieldVerifyRequest, user: dict[str, Any] = Depends(require_roles(*VERIFIER_ROLES))
) -> dict:
    """Lineman closes the inspection; runs Node 6 and persists the ground-truth retrain label."""
    await agent_orchestrator.authorize_ticket(str(ticket_id), user)
    return await agent_orchestrator.field_verify(str(ticket_id), body.fault_confirmed, body.notes, user["username"])
