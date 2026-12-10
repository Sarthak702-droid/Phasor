"""Shared LangGraph state (spec §5.2) plus orchestration bookkeeping fields."""

from typing import Any, Literal, TypedDict


class PhasorAgentState(TypedDict, total=False):
    thread_id: str
    dt_id: str
    risk_score: float
    risk_tier: str
    estimated_days_to_failure: int | None
    anomaly_flag: bool
    shap_top_drivers: list[dict[str, Any]]
    recent_nlp_signals: list[dict[str, Any]]
    # Agent-generated artifacts
    diagnostic_brief: str
    sop_citations: list[str]
    inspection_checklist: list[str]
    required_spares: list[str]
    weather_window_status: str
    recommended_crew_id: str | None
    # Human-in-the-Loop (HITL) control fields
    sde_decision: Literal["approve", "edit", "reject"] | None
    sde_edits: dict[str, Any] | None
    sde_reviewer_id: str | None
    # Execution & closed-loop verification
    work_order_id: str | None
    lineman_feedback_text: str | None
    verified_by: str | None
    verified_fault_label: int | None
    # --- orchestration bookkeeping (not in the spec contract) ---
    dt_code: str
    rated_kva: int
    subdivision_code: str
    lat: float
    lon: float
    prediction_id: str | None
    trigger_source: str
    suspected_fault: str
    secondary_fault: str | None
    checklist_items: list[dict[str, Any]]
    retrieved_sop: list[dict[str, Any]]
    weather: dict[str, Any]
    crew_candidates: list[dict[str, Any]]
    guardrail_events: list[dict[str, Any]]
    llm_used: dict[str, bool]
    workflow_status: str
    rejection_reason: str | None
    ground_truth_label_id: str | None
