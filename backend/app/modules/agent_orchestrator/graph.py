"""
LangGraph StateGraph (spec §5.1):

  diagnostic_triage_agent -> sop_rag_planner_agent -> dispatch_coordinator_agent
      -> [HITL interrupt_before] dispatch_executor --reject--> END (rejection logged)
                                                  --approve/edit--> [interrupt_before] closed_loop_verifier -> END

Hard pause: the graph is compiled with interrupt_before=["dispatch_executor", "closed_loop_verifier"].
No work order or lineman message can be produced unless an SDE decision of approve/edit is in state,
and dispatch_executor re-checks that decision itself (defence in depth).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import orjson
from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from app.db.session import AsyncSessionLocal
from app.modules.agent_orchestrator import tools
from app.modules.agent_orchestrator.guardrails import (
    ungrounded_numbers,
    validate_fault_category,
    validate_step_selection,
)
from app.modules.agent_orchestrator.llm import chat_json
from app.modules.agent_orchestrator.state import PhasorAgentState
from app.modules.dispatch.schemas import DispatchCreateRequest
from app.modules.nlp.signals import parse_note
from app.modules.nlp.taxonomy import SPEC_CATEGORIES

logger = logging.getLogger(__name__)

HITL_NODES = ["dispatch_executor", "closed_loop_verifier"]
MAX_FAULT_STEPS = 8

FEATURE_FAULT_HINTS: dict[str, str] = {
    "oil_leak_signals_60d": "OIL_LEAK",
    "bushing_signals_60d": "BUSHING_FAULT",
    "humidity_x_bushing": "BUSHING_FAULT",
    "insulation_signals_60d": "INSULATION_STRESS",
    "humidity_mean_30d": "INSULATION_STRESS",
    "fuse_trip_signals_60d": "FUSE_TRIP",
}
THERMAL_PREFIXES = ("aging_factor", "hotspot", "oil_temp", "thermal_", "load_", "overload_", "unbalance", "ambient_")


def _feature_fault(feature: str) -> str | None:
    if feature in FEATURE_FAULT_HINTS:
        return FEATURE_FAULT_HINTS[feature]
    if feature.startswith(THERMAL_PREFIXES):
        return "THERMAL_OVERLOAD"
    return None


NOTE_VOTE_WEIGHT = 1.5  # direct field observations outweigh any single model attribution
SHAP_VOTE_CAP_PER_CATEGORY = 2.0  # correlated features (e.g. 6 thermal ones) must not out-vote field evidence
SECONDARY_FAULT_RATIO = 0.5


def infer_suspected_fault(
    shap: list[dict[str, Any]], notes: list[dict[str, Any]]
) -> tuple[str, str | None, dict[str, float]]:
    """Evidence-weighted vote over recent non-routine NLP signals and positive SHAP attributions."""
    votes: dict[str, float] = defaultdict(float)
    for n in notes:
        if n["fault_category"] != "ROUTINE_OK":
            votes[n["fault_category"]] += NOTE_VOTE_WEIGHT * float(n["severity"]) * (1.0 + 0.25 * n.get("repeat_count_30d", 0))
    shap_votes: dict[str, float] = defaultdict(float)
    for d in shap:
        cat = _feature_fault(d["feature"])
        if cat and d["impact"] > 0:
            shap_votes[cat] += float(d["impact"])
    for cat, v in shap_votes.items():
        votes[cat] += min(v, SHAP_VOTE_CAP_PER_CATEGORY)
    if not votes:
        return "ROUTINE_OK", None, {}
    ranked = sorted(votes, key=lambda c: -votes[c])
    secondary = ranked[1] if len(ranked) > 1 and votes[ranked[1]] >= SECONDARY_FAULT_RATIO * votes[ranked[0]] else None
    return ranked[0], secondary, {k: round(v, 3) for k, v in votes.items()}


def _template_brief(s: PhasorAgentState, evidence: dict[str, Any], fault: str, secondary: str | None = None) -> str:
    drivers = [d for d in s.get("shap_top_drivers", []) if d["impact"] > 0][:3]
    driver_txt = "; ".join(f"{d['label']} = {d['value']}" for d in drivers) or "no dominant driver"
    notes = [n for n in s.get("recent_nlp_signals", []) if n["fault_category"] != "ROUTINE_OK"]
    if notes:
        worst = max(notes, key=lambda n: n["severity"])
        note_txt = (
            f"{len(notes)} recent fault report(s); most severe: \"{worst['note'][:90]}\" "
            f"({worst['fault_category']}, severity {worst['severity']})."
        )
    else:
        note_txt = "No recent fault reports in lineman notes."
    anomaly = " Isolation-forest flags this unit as an operating-pattern anomaly." if s.get("anomaly_flag") else ""
    days = s.get("estimated_days_to_failure")
    return (
        f"{evidence['dt_code']} ({evidence['rated_kva']} kVA) scores {s['risk_score']}/100 ({s['risk_tier']}) "
        f"with {round(evidence['prob_30d'] * 100, 1)}% 30-day failure probability; Cox survival median about "
        f"{days} days (hazard ratio {evidence['hazard_ratio']}x fleet average). Top drivers: {driver_txt}. "
        f"{note_txt}{anomaly} Suspected fault class: {fault}"
        + (f" (secondary: {secondary})." if secondary else ".")
    )


# ============================================================================ Node 1


async def diagnostic_triage_agent(state: PhasorAgentState) -> dict[str, Any]:
    async with AsyncSessionLocal() as db:
        ev = await tools.get_dt_risk_and_shap(db, state["dt_id"])
        notes = await tools.get_recent_nlp_notes(db, state["dt_id"])
        if ev is None or ev["risk_score"] is None:
            raise ValueError("Transformer has no risk snapshot; run scoring first")
        shap = ev["shap_drivers"] or []
        partial: PhasorAgentState = {
            "risk_score": float(ev["risk_score"]),
            "risk_tier": ev["risk_tier"],
            "estimated_days_to_failure": ev["estimated_days_to_failure"],
            "anomaly_flag": bool(ev["anomaly_flag"]),
            "shap_top_drivers": shap,
            "recent_nlp_signals": notes,
        }
        fault, secondary, votes = infer_suspected_fault(shap, notes)
        evidence = {
            "dt_code": ev["dt_code"],
            "rated_kva": ev["rated_kva"],
            "risk_score": ev["risk_score"],
            "risk_tier": ev["risk_tier"],
            "prob_30d": ev["prob_30d"],
            "prob_90d": ev["prob_90d"],
            "estimated_days_to_failure": ev["estimated_days_to_failure"],
            "hazard_ratio": ev["hazard_ratio"],
            "anomaly_flag": ev["anomaly_flag"],
            "shap_top5": [{k: d[k] for k in ("label", "value", "impact")} for d in shap],
            "lineman_notes": notes,
            "evidence_fault_votes": votes,
        }
        brief = _template_brief({**state, **partial}, evidence, fault, secondary)
        guard: list[dict[str, Any]] = []
        llm_used = False
        out = await chat_json(
            "You are a distribution-transformer reliability engineer writing a triage brief for a sub-division "
            "engineer. Use ONLY facts present in EVIDENCE; never invent readings, dates or numbers. "
            'Return JSON: {"diagnostic_brief": "<= 90 words", "suspected_fault": one of '
            '["OIL_LEAK","BUSHING_FAULT","THERMAL_OVERLOAD","INSULATION_STRESS","FUSE_TRIP","ROUTINE_OK"]}',
            "EVIDENCE:\n" + orjson.dumps(evidence, default=str).decode(),
            max_tokens=400,
            schema={
                "type": "object",
                "properties": {
                    "diagnostic_brief": {"type": "string"},
                    "suspected_fault": {"type": "string", "enum": sorted(SPEC_CATEGORIES)},
                },
                "required": ["diagnostic_brief", "suspected_fault"],
            },
        )
        if out:
            cand = str(out.get("diagnostic_brief", "")).strip()
            bad = ungrounded_numbers(cand, evidence)
            # The LLM may only pick among categories the evidence voted for; it may downgrade to ROUTINE_OK
            # only when there is no fault evidence at all (guards against prompt-injected notes).
            allowed = set(votes) if votes else {"ROUTINE_OK"}
            llm_fault = validate_fault_category(out.get("suspected_fault"), allowed)
            if cand and not bad and len(cand) <= 1200:
                brief, llm_used = cand, True
                if llm_fault:
                    fault = llm_fault
            else:
                guard.append({"node": "diagnostic_triage_agent", "rule": "numbers_must_come_from_evidence", "ungrounded": bad})
        await tools.audit(
            db,
            thread_id=state["thread_id"],
            dt_id=state["dt_id"],
            node="diagnostic_triage_agent",
            event_type="DIAGNOSIS_COMPLETED",
            actor="agent",
            payload={"suspected_fault": fault, "llm_used": llm_used, "guardrail_events": guard, "votes": votes},
        )
        await db.commit()
    return {
        **partial,
        "dt_code": ev["dt_code"],
        "rated_kva": int(ev["rated_kva"]),
        "subdivision_code": ev["subdivision_code"],
        "lat": float(ev["lat"]),
        "lon": float(ev["lon"]),
        "prediction_id": ev["prediction_id"],
        "diagnostic_brief": brief,
        "suspected_fault": fault,
        "secondary_fault": secondary if secondary != fault else None,
        "guardrail_events": state.get("guardrail_events", []) + guard,
        "llm_used": {**state.get("llm_used", {}), "diagnostic_triage_agent": llm_used},
    }


# ============================================================================ Node 2


def _checklist_item(no: int, text_: str, chunk: dict[str, Any], category: str) -> dict[str, Any]:
    return {
        "step_no": no,
        "category": category,
        "instruction_en": text_,
        "instruction_hi": None,
        "citation": chunk["chunk_id"],
        "citation_title": f"{chunk['doc_title']} — {chunk['section']}",
        "completed": False,
    }


async def sop_rag_planner_agent(state: PhasorAgentState) -> dict[str, Any]:
    fault = state["suspected_fault"]
    async with AsyncSessionLocal() as db:
        found = await tools.search_sop_manuals_pgvector(db, fault, state["rated_kva"])
        fault_chunks = [c for c in found["fault_chunks"] if not c["is_safety_lockout"]]
        safety = found["safety_chunks"]
        secondary = state.get("secondary_fault")
        if secondary:
            extra = await tools.search_sop_manuals_pgvector(db, secondary, state["rated_kva"])
            seen = {c["chunk_id"] for c in fault_chunks}
            sec = [c for c in extra["fault_chunks"] if not c["is_safety_lockout"] and c["chunk_id"] not in seen]
            # Interleave: primary's top chunk, secondary's top chunk, then the rest.
            fault_chunks = fault_chunks[:1] + sec[:1] + fault_chunks[1:] + sec[1:2]

        candidates: dict[str, dict[str, Any]] = {}
        for ci, chunk in enumerate(fault_chunks, start=1):
            for si, step in enumerate(chunk["steps"] or [], start=1):
                candidates[f"S{ci}.{si}"] = {"text": step, "chunk": chunk}

        deterministic = [sid for sid in candidates if sid.startswith(("S1.", "S2."))][:MAX_FAULT_STEPS]
        guard: list[dict[str, Any]] = []
        llm_used = False
        out = await chat_json(
            "You plan a field inspection checklist for a distribution transformer. Select and order ONLY step IDs "
            "from CANDIDATE_STEPS that address the diagnosis. Do not write new steps. "
            'Return JSON: {"selected_step_ids": ["S1.1", ...]} with 4 to 8 IDs.',
            "DIAGNOSIS:\n" + state.get("diagnostic_brief", "") + "\n\nCANDIDATE_STEPS:\n"
            + "\n".join(f"{sid}: {c['text']} (source {c['chunk']['chunk_id']})" for sid, c in candidates.items()),
            max_tokens=300,
            schema={
                "type": "object",
                "properties": {"selected_step_ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["selected_step_ids"],
            },
        )
        selected = deterministic
        if out is not None:
            valid = validate_step_selection(out.get("selected_step_ids"), candidates)
            dropped = [s for s in (out.get("selected_step_ids") or []) if s not in valid]
            if dropped:
                guard.append({"node": "sop_rag_planner_agent", "rule": "steps_must_cite_retrieved_sop", "dropped": dropped})
            if len(valid) >= 3:
                selected, llm_used = valid[:MAX_FAULT_STEPS], True

        items: list[dict[str, Any]] = []
        lockout = [c for c in safety if "isolation" in c["section"].lower() and "restoration" not in c["section"].lower()]
        restore = [c for c in safety if "restoration" in c["section"].lower()]
        for chunk in lockout:
            for step in chunk["steps"]:
                items.append(_checklist_item(len(items) + 1, step, chunk, "SAFETY_LOCKOUT"))
        for sid in selected:
            c = candidates[sid]
            items.append(_checklist_item(len(items) + 1, c["text"], c["chunk"], fault))
        for chunk in restore:
            for step in chunk["steps"]:
                items.append(_checklist_item(len(items) + 1, step, chunk, "RESTORATION"))

        used_chunks = {i["citation"]: None for i in items}
        spares: dict[str, None] = {}
        for chunk in [*lockout, *(candidates[s]["chunk"] for s in selected)]:
            for sp in chunk["spares"] or []:
                spares[sp] = None
        await tools.audit(
            db,
            thread_id=state["thread_id"],
            dt_id=state["dt_id"],
            node="sop_rag_planner_agent",
            event_type="SOP_PLAN_COMPLETED",
            actor="agent",
            payload={"citations": list(used_chunks), "steps": len(items), "llm_used": llm_used, "guardrail_events": guard},
        )
        await db.commit()
    return {
        "retrieved_sop": [
            {k: c.get(k) for k in ("chunk_id", "doc_title", "section", "similarity", "rank_score")} for c in [*fault_chunks, *safety]
        ],
        "checklist_items": items,
        "inspection_checklist": [f"{i['instruction_en']} [{i['citation']}]" for i in items],
        "sop_citations": list(used_chunks),
        "required_spares": list(spares)[:12],
        "guardrail_events": state.get("guardrail_events", []) + guard,
        "llm_used": {**state.get("llm_used", {}), "sop_rag_planner_agent": llm_used},
    }


# ============================================================================ Node 3


async def dispatch_coordinator_agent(state: PhasorAgentState) -> dict[str, Any]:
    weather = await tools.get_open_meteo_forecast(state["lat"], state["lon"])
    status_txt = tools.weather_window_status(weather)
    async with AsyncSessionLocal() as db:
        crews = await tools.get_available_crews(db, state["subdivision_code"], state["lat"], state["lon"])
        available = [c for c in crews if c["is_available"]]
        recommended = (available or crews or [None])[0]
        await tools.set_workflow_status(
            db,
            state["thread_id"],
            "AWAITING_SDE_APPROVAL",
            summary={
                "risk_score": state["risk_score"],
                "suspected_fault": state["suspected_fault"],
                "weather_window_status": status_txt,
                "recommended_crew_id": recommended["crew_id"] if recommended else None,
            },
        )
        await tools.audit(
            db,
            thread_id=state["thread_id"],
            dt_id=state["dt_id"],
            node="dispatch_coordinator_agent",
            event_type="AWAITING_SDE_APPROVAL",
            actor="agent",
            payload={"weather_window_status": status_txt, "crew_candidates": [c["crew_code"] for c in crews[:5]]},
        )
        await db.commit()
    return {
        "weather": weather,
        "weather_window_status": status_txt,
        "crew_candidates": crews[:5],
        "recommended_crew_id": recommended["crew_id"] if recommended else None,
        "workflow_status": "AWAITING_SDE_APPROVAL",
    }


# ============================================================================ Node 5 (HITL-gated)


def merge_sde_checklist(items: list[dict[str, Any]], sde_steps: list[str]) -> list[dict[str, Any]]:
    """The SDE may replace the fault-specific steps, but never the mandatory isolation (before) and
    restoration (after) safety steps: those are always kept from the cited safety SOP."""
    lockout = [i for i in items if i.get("category") == "SAFETY_LOCKOUT"]
    restore = [i for i in items if i.get("category") == "RESTORATION"]
    edited = [
        {"category": "SDE_EDIT", "instruction_en": str(t), "instruction_hi": None, "citation": "SDE_EDIT", "completed": False}
        for t in sde_steps
    ]
    return [{**it, "step_no": n} for n, it in enumerate([*lockout, *edited, *restore], start=1)]


async def dispatch_executor(state: PhasorAgentState) -> dict[str, Any]:
    decision = state.get("sde_decision")
    reviewer = state.get("sde_reviewer_id") or "unknown-sde"
    async with AsyncSessionLocal() as db:
        if decision not in ("approve", "edit"):
            reason = (state.get("sde_edits") or {}).get("reason") or "Rejected by SDE"
            await tools.set_workflow_status(db, state["thread_id"], "REJECTED", sde_decision=decision or "reject", reviewer_id=reviewer)
            await tools.audit(
                db, thread_id=state["thread_id"], dt_id=state["dt_id"], node="dispatch_executor",
                event_type="WORKFLOW_REJECTED", actor=reviewer, payload={"reason": reason},
            )
            await db.commit()
            return {"workflow_status": "REJECTED", "rejection_reason": reason}

        edits = state.get("sde_edits") or {}
        crew_id = edits.get("recommended_crew_id") or state.get("recommended_crew_id")
        if edits.get("recommended_crew_id"):
            ok = (
                await db.execute(
                    text("SELECT 1 FROM crews WHERE crew_id = CAST(:c AS uuid) AND subdivision_code = :s"),
                    {"c": crew_id, "s": state["subdivision_code"]},
                )
            ).scalar()
            if not ok:
                # Raised before any write: the orchestrator hands the decision back to the SDE.
                raise HTTPException(status_code=422, detail="Edited crew does not belong to this transformer's sub-division")
        items = state.get("checklist_items", [])
        if decision == "edit" and edits.get("inspection_checklist"):
            items = merge_sde_checklist(items, edits["inspection_checklist"])
        spares = edits.get("required_spares") or state.get("required_spares", [])
        if not crew_id:
            await tools.set_workflow_status(db, state["thread_id"], "FAILED")
            await tools.audit(db, thread_id=state["thread_id"], dt_id=state["dt_id"], node="dispatch_executor",
                              event_type="DISPATCH_FAILED", actor=reviewer, payload={"error": "no crew available"})
            await db.commit()
            return {"workflow_status": "FAILED", "rejection_reason": "No crew available in sub-division"}

        from app.modules.dispatch.service import DispatchService

        try:
            wo = await DispatchService.dispatch_crew(
                db,
                DispatchCreateRequest(
                    dt_id=state["dt_id"], assigned_crew_id=crew_id, dispatched_by=reviewer[:80], custom_checklist=items
                ),
            )
        except HTTPException as exc:
            async with AsyncSessionLocal() as db2:
                await tools.set_workflow_status(db2, state["thread_id"], "FAILED")
                await tools.audit(db2, thread_id=state["thread_id"], dt_id=state["dt_id"], node="dispatch_executor",
                                  event_type="DISPATCH_FAILED", actor=reviewer, payload={"error": str(exc.detail)})
                await db2.commit()
            return {"workflow_status": "FAILED", "rejection_reason": str(exc.detail)}

        order_id = str(wo["order_id"])
        await db.execute(
            text("UPDATE dispatch_work_orders SET recommended_spares = CAST(:sp AS jsonb) WHERE order_id = CAST(:o AS uuid)"),
            {"sp": orjson.dumps(list(spares)).decode(), "o": order_id},
        )
        await tools.set_workflow_status(db, state["thread_id"], "DISPATCHED", work_order_id=order_id, sde_decision=decision, reviewer_id=reviewer)
        await tools.audit(
            db, thread_id=state["thread_id"], dt_id=state["dt_id"], node="dispatch_executor", event_type="WORK_ORDER_CREATED",
            actor=reviewer,
            payload={"work_order_id": order_id, "crew_id": crew_id, "decision": decision, "edits": edits,
                     "notifications": [n["channel"] for n in wo.get("notifications", [])]},
        )
        await db.commit()
    return {
        "work_order_id": order_id,
        "recommended_crew_id": crew_id,
        "checklist_items": items,
        "inspection_checklist": [f"{i['instruction_en']} [{i['citation']}]" for i in items],
        "required_spares": spares,
        "workflow_status": "DISPATCHED",
    }


# ============================================================================ Node 6


async def closed_loop_verifier(state: PhasorAgentState) -> dict[str, Any]:
    label = state.get("verified_fault_label")
    if label not in (0, 1):
        raise ValueError("closed_loop_verifier requires verified_fault_label of 0 or 1")
    feedback = state.get("lineman_feedback_text") or ""
    verifier = (state.get("verified_by") or "FIELD_LINEMAN")[:80]
    parsed = await run_in_threadpool(parse_note, feedback) if feedback else None
    fault_type = (parsed.fault_category if parsed and parsed.fault_category != "ROUTINE_OK" else state.get("suspected_fault")) if label else None
    async with AsyncSessionLocal() as db:
        label_id = await tools.save_ground_truth_label(
            db, state["dt_id"], state.get("work_order_id"), int(label),
            fault_type=fault_type, notes=feedback, verified_by=verifier,
        )
        await tools.set_workflow_status(db, state["thread_id"], "CLOSED", summary={"verified_fault_label": label, "fault_type": fault_type})
        await tools.audit(
            db, thread_id=state["thread_id"], dt_id=state["dt_id"], node="closed_loop_verifier",
            event_type="GROUND_TRUTH_SAVED", actor=verifier,
            payload={"label": label, "label_id": label_id, "fault_type": fault_type,
                     "parsed_feedback": parsed.as_dict() if parsed else None},
        )
        await db.commit()
    return {"workflow_status": "CLOSED", "ground_truth_label_id": label_id}


def _after_dispatch(state: PhasorAgentState) -> str:
    return END if state.get("workflow_status") in ("REJECTED", "FAILED") else "closed_loop_verifier"


def build_graph(checkpointer: Any):
    g = StateGraph(PhasorAgentState)
    g.add_node("diagnostic_triage_agent", diagnostic_triage_agent)
    g.add_node("sop_rag_planner_agent", sop_rag_planner_agent)
    g.add_node("dispatch_coordinator_agent", dispatch_coordinator_agent)
    g.add_node("dispatch_executor", dispatch_executor)
    g.add_node("closed_loop_verifier", closed_loop_verifier)
    g.add_edge(START, "diagnostic_triage_agent")
    g.add_edge("diagnostic_triage_agent", "sop_rag_planner_agent")
    g.add_edge("sop_rag_planner_agent", "dispatch_coordinator_agent")
    g.add_edge("dispatch_coordinator_agent", "dispatch_executor")
    g.add_conditional_edges("dispatch_executor", _after_dispatch, ["closed_loop_verifier", END])
    g.add_edge("closed_loop_verifier", END)
    return g.compile(checkpointer=checkpointer, interrupt_before=HITL_NODES)
