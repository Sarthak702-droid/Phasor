"""Agent orchestrator lifecycle: PostgresSaver checkpointer, triage start, HITL decision, field verification."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.db.session import AsyncSessionLocal
from app.modules.agent_orchestrator import tools
from app.modules.agent_orchestrator.graph import build_graph

logger = logging.getLogger(__name__)
settings = get_settings()

STALE_RUNNING_MINUTES = 30          # RUNNING longer than this = crashed mid-graph -> FAILED (reaper)
REJECTION_COOLDOWN_DAYS = 7         # an SDE rejection suppresses auto-triage of that DT for this long
CHECKPOINTER_RETRY_SECONDS = 60.0   # in-memory fallback is temporary; Postgres is retried after this
OPEN_WO_STATUSES = ("OPEN", "DISPATCHED", "IN_PROGRESS")
GLOBAL_ROLES = ("OPS_HEAD", "DATA_ADMIN")  # not restricted to a sub-division

PUBLIC_STATE_KEYS = (
    "thread_id", "dt_id", "dt_code", "risk_score", "risk_tier", "estimated_days_to_failure", "anomaly_flag",
    "shap_top_drivers", "recent_nlp_signals", "suspected_fault", "diagnostic_brief", "sop_citations",
    "inspection_checklist", "checklist_items", "required_spares", "weather_window_status", "weather",
    "recommended_crew_id", "crew_candidates", "sde_decision", "sde_edits", "sde_reviewer_id", "work_order_id",
    "lineman_feedback_text", "verified_fault_label", "workflow_status", "rejection_reason", "guardrail_events",
    "llm_used", "ground_truth_label_id", "retrieved_sop",
)


def _pg_conninfo() -> str:
    url = settings.DATABASE_SYNC_URL
    for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql://" + url[len(prefix):]
    return url


class AgentOrchestrator:
    def __init__(self) -> None:
        self._graph: Any = None
        self._pool: Any = None
        self._lock = asyncio.Lock()
        self.checkpointer_kind = "uninitialised"
        self._retry_postgres_at = 0.0

    def _needs_init(self) -> bool:
        if self._graph is None:
            return True
        return self.checkpointer_kind == "memory" and time.monotonic() >= self._retry_postgres_at

    async def graph(self) -> Any:
        if not self._needs_init():
            return self._graph
        async with self._lock:
            if self._needs_init():
                pool = None
                try:
                    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                    from psycopg.rows import dict_row
                    from psycopg_pool import AsyncConnectionPool

                    pool = AsyncConnectionPool(
                        conninfo=_pg_conninfo(),
                        max_size=10,
                        open=False,
                        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                    )
                    await pool.open(wait=True, timeout=15)
                    saver = AsyncPostgresSaver(pool)
                    await saver.setup()
                    self._pool = pool
                    self._graph = build_graph(saver)
                    self.checkpointer_kind = "postgres"
                except Exception as exc:  # pragma: no cover - only when Postgres is unreachable
                    if pool is not None:
                        await pool.close()
                    self._retry_postgres_at = time.monotonic() + CHECKPOINTER_RETRY_SECONDS
                    if self._graph is None:
                        # Degraded mode: threads are process-local until Postgres comes back.
                        logger.error("PostgresSaver unavailable (%s); using in-memory checkpoints, retrying in %.0fs",
                                     exc, CHECKPOINTER_RETRY_SECONDS)
                        from langgraph.checkpoint.memory import InMemorySaver

                        self._graph = build_graph(InMemorySaver())
                        self.checkpointer_kind = "memory"
        return self._graph

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
        self._pool, self._graph = None, None

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    async def _snapshot(self, thread_id: str) -> dict[str, Any]:
        graph = await self.graph()
        snap = await graph.aget_state(self._config(thread_id))
        values = snap.values or {}
        return {
            **{k: values.get(k) for k in PUBLIC_STATE_KEYS},
            "next_nodes": list(snap.next or []),
            "paused_for_hitl": "dispatch_executor" in (snap.next or ()),
            "awaiting_field_verification": "closed_loop_verifier" in (snap.next or ()),
        }

    # ------------------------------------------------------------------ triage

    async def start_triage(self, dt_id: str, *, trigger_source: str = "SDE_MANUAL", actor: str = "SDE") -> dict[str, Any]:
        thread_id = tools.new_thread_id()
        async with AsyncSessionLocal() as db:
            ev = await tools.get_dt_risk_and_shap(db, dt_id)
            if ev is None:
                raise HTTPException(status_code=404, detail="Distribution transformer not found")
            if ev["risk_score"] is None:
                raise HTTPException(status_code=409, detail="Transformer not scored yet; run POST /risk/score-batch")
            active_wo = await tools.has_active_work_order(db, dt_id)
            if active_wo:
                raise HTTPException(status_code=409, detail=f"Transformer already has active work order {active_wo}")
            inserted = (
                await db.execute(
                    text(
                        """
                        INSERT INTO agent_workflows (thread_id, dt_id, status, trigger_source, risk_score)
                        VALUES (:th, CAST(:dt AS uuid), 'RUNNING', :src, :rs)
                        ON CONFLICT DO NOTHING
                        RETURNING thread_id
                        """
                    ),
                    {"th": thread_id, "dt": dt_id, "src": trigger_source[:32], "rs": ev["risk_score"]},
                )
            ).scalar()
            if inserted is None:
                existing = (
                    await db.execute(
                        text(
                            "SELECT thread_id FROM agent_workflows WHERE dt_id = CAST(:dt AS uuid) "
                            "AND status IN ('RUNNING', 'AWAITING_SDE_APPROVAL')"
                        ),
                        {"dt": dt_id},
                    )
                ).scalar()
                raise HTTPException(status_code=409, detail=f"Open triage workflow already exists: {existing}")
            await tools.audit(db, thread_id=thread_id, dt_id=dt_id, node="trigger", event_type="TRIAGE_STARTED",
                              actor=actor, payload={"trigger_source": trigger_source, "risk_score": ev["risk_score"]})
            await db.commit()

        graph = await self.graph()
        try:
            await graph.ainvoke(
                {"thread_id": thread_id, "dt_id": dt_id, "trigger_source": trigger_source, "guardrail_events": [], "llm_used": {}},
                self._config(thread_id),
            )
        except BaseException as exc:
            # BaseException: a cancelled request / worker shutdown must not leave the row RUNNING forever.
            logger.exception("Triage workflow %s failed", thread_id)
            await asyncio.shield(self._mark_failed(thread_id, dt_id, "graph", exc))
            if not isinstance(exc, Exception):
                raise
            raise HTTPException(status_code=500, detail=f"Triage workflow failed: {exc}") from exc
        return await self._snapshot(thread_id)

    async def auto_triage(self, threshold: float | None = None, limit: int = 5) -> list[dict[str, Any]]:
        """Spec trigger: every DT with risk >= threshold and no open workflow / work order."""
        thr = threshold if threshold is not None else settings.AGENT_TRIAGE_RISK_THRESHOLD
        await self.reconcile_workflows()
        async with AsyncSessionLocal() as db:
            ids = (
                await db.execute(
                    text(
                        """
                        SELECT rp.dt_id::text FROM risk_predictions rp
                        WHERE rp.is_latest AND rp.risk_score >= :thr
                          AND NOT EXISTS (SELECT 1 FROM agent_workflows aw WHERE aw.dt_id = rp.dt_id
                                          AND aw.status IN ('RUNNING', 'AWAITING_SDE_APPROVAL'))
                          AND NOT EXISTS (SELECT 1 FROM agent_workflows aw WHERE aw.dt_id = rp.dt_id
                                          AND aw.status = 'REJECTED'
                                          AND aw.updated_at > now() - make_interval(days => :cooldown))
                          AND NOT EXISTS (SELECT 1 FROM dispatch_work_orders wo WHERE wo.dt_id = rp.dt_id
                                          AND wo.status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS'))
                        ORDER BY rp.risk_score DESC
                        LIMIT :lim
                        """
                    ),
                    {"thr": thr, "lim": limit, "cooldown": REJECTION_COOLDOWN_DAYS},
                )
            ).scalars().all()
        out = []
        for dt_id in ids:
            try:
                res = await self.start_triage(dt_id, trigger_source="AUTO_RISK_THRESHOLD", actor="phasor-scheduler")
                out.append({"dt_id": dt_id, "thread_id": res["thread_id"], "status": res.get("workflow_status")})
            except HTTPException as exc:
                out.append({"dt_id": dt_id, "error": exc.detail})
        return out

    async def reconcile_workflows(self) -> dict[str, int]:
        """Repair workflow rows the graph can no longer move on its own.

        * RUNNING for > STALE_RUNNING_MINUTES  -> FAILED (process died / request cancelled mid-graph).
        * DISPATCHED whose work order was closed or cancelled outside the agent (PWA sync, SDE cancel)
          -> CLOSED, so the DT becomes eligible for triage again.
        """
        async with AsyncSessionLocal() as db:
            stale = (
                await db.execute(
                    text(
                        """
                        UPDATE agent_workflows SET status = 'FAILED', updated_at = now(),
                               summary = summary || '{"error": "stale RUNNING workflow reaped"}'::jsonb
                        WHERE status = 'RUNNING' AND updated_at < now() - make_interval(mins => :m)
                        RETURNING thread_id, dt_id::text
                        """
                    ),
                    {"m": STALE_RUNNING_MINUTES},
                )
            ).all()
            orphaned = (
                await db.execute(
                    text(
                        """
                        UPDATE agent_workflows aw SET status = 'CLOSED', updated_at = now(),
                               summary = aw.summary || jsonb_build_object('closed_by', 'work_order_' || wo.status)
                        FROM dispatch_work_orders wo
                        WHERE aw.status = 'DISPATCHED' AND wo.order_id = aw.work_order_id
                          AND wo.status NOT IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS')
                        RETURNING aw.thread_id, aw.dt_id::text, wo.status
                        """
                    )
                )
            ).all()
            for th, dt in stale:
                await tools.audit(db, thread_id=th, dt_id=dt, node="reconciler", event_type="WORKFLOW_FAILED",
                                  actor="phasor-scheduler", payload={"reason": "stale RUNNING"})
            for th, dt, wo_status in orphaned:
                await tools.audit(db, thread_id=th, dt_id=dt, node="reconciler", event_type="WORKFLOW_CLOSED",
                                  actor="phasor-scheduler", payload={"work_order_status": wo_status})
            await db.commit()
        return {"reaped_running": len(stale), "closed_orphaned": len(orphaned)}

    # ------------------------------------------------------------------ HITL decision

    async def decide(
        self, thread_id: str, decision: str, reviewer_id: str, edits: dict[str, Any] | None
    ) -> dict[str, Any]:
        async with AsyncSessionLocal() as db:
            cur = (await db.execute(text("SELECT status FROM agent_workflows WHERE thread_id = :th"), {"th": thread_id})).scalar()
        if cur is None:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if cur != "AWAITING_SDE_APPROVAL":
            raise HTTPException(status_code=409, detail=f"Workflow is {cur}, not awaiting SDE approval")
        # Check the checkpoint BEFORE claiming the row, so a 409 here never strands the workflow in RUNNING.
        graph = await self.graph()
        cfg = self._config(thread_id)
        snap = await graph.aget_state(cfg)
        if "dispatch_executor" not in (snap.next or ()):
            raise HTTPException(status_code=409, detail="Graph is not paused at the HITL gate yet; retry shortly")

        async with AsyncSessionLocal() as db:
            # Atomic claim = double-approve guard.
            row = (
                await db.execute(
                    text(
                        "UPDATE agent_workflows SET status = 'RUNNING', updated_at = now() "
                        "WHERE thread_id = :th AND status = 'AWAITING_SDE_APPROVAL' RETURNING dt_id::text"
                    ),
                    {"th": thread_id},
                )
            ).scalar()
            if row is None:
                cur = (await db.execute(text("SELECT status FROM agent_workflows WHERE thread_id = :th"), {"th": thread_id})).scalar()
                if cur is None:
                    raise HTTPException(status_code=404, detail="Workflow not found")
                raise HTTPException(status_code=409, detail=f"Workflow is {cur}, not awaiting SDE approval")
            await tools.audit(db, thread_id=thread_id, dt_id=row, node="hitl_gate", event_type=f"SDE_{decision.upper()}",
                              actor=reviewer_id, payload={"decision": decision, "edits": edits or {}})
            await db.commit()

        try:
            await graph.aupdate_state(cfg, {"sde_decision": decision, "sde_edits": edits or {}, "sde_reviewer_id": reviewer_id})
            await graph.ainvoke(None, cfg)
        except HTTPException as exc:
            # Validation of the SDE's edits failed inside the executor: hand the decision back to the SDE.
            async with AsyncSessionLocal() as db:
                await tools.set_workflow_status(db, thread_id, "AWAITING_SDE_APPROVAL")
                await db.commit()
            raise exc
        except BaseException as exc:
            logger.exception("Workflow %s failed after SDE decision", thread_id)
            await asyncio.shield(self._mark_failed(thread_id, row, "dispatch_executor", exc))
            if not isinstance(exc, Exception):
                raise
            raise HTTPException(status_code=500, detail=f"Workflow failed after decision: {exc}") from exc
        return await self._snapshot(thread_id)

    @staticmethod
    async def _mark_failed(thread_id: str, dt_id: str | None, node: str, exc: BaseException) -> None:
        async with AsyncSessionLocal() as db:
            await tools.set_workflow_status(db, thread_id, "FAILED", summary={"error": str(exc)[:500]})
            await tools.audit(db, thread_id=thread_id, dt_id=dt_id, node=node, event_type="WORKFLOW_FAILED",
                              actor="agent", payload={"error": str(exc)[:2000]})
            await db.commit()

    # ------------------------------------------------------------------ closed loop

    async def field_verify(self, ticket_id: str, fault_confirmed: bool, notes: str, verified_by: str) -> dict[str, Any]:
        from app.modules.dispatch.schemas import FieldSyncRequest
        from app.modules.dispatch.service import DispatchService

        async with AsyncSessionLocal() as db:
            wo = (
                await db.execute(
                    text(
                        "SELECT order_id::text, dt_id::text, status, field_outcome "
                        "FROM dispatch_work_orders WHERE order_id = CAST(:t AS uuid)"
                    ),
                    {"t": ticket_id},
                )
            ).mappings().first()
            if wo is None:
                raise HTTPException(status_code=404, detail="Work order (ticket) not found")
            if wo["status"] in ("OPEN", "DISPATCHED", "IN_PROGRESS"):
                outcome = "FAULT_FOUND" if fault_confirmed else "FALSE_ALARM"
                await DispatchService.sync_field_work_order(
                    db,
                    FieldSyncRequest(
                        order_id=ticket_id,
                        target_status="VERIFIED_CLOSED" if fault_confirmed else "FALSE_ALARM_CLOSED",
                        field_outcome=outcome,
                        lineman_notes=notes or None,
                    ),
                    idempotency_key=f"field-verify-{ticket_id}",
                )
            elif wo["status"] == "CANCELLED":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Work order was cancelled")
            elif wo["field_outcome"] in ("FAULT_FOUND", "FALSE_ALARM") and (wo["field_outcome"] == "FAULT_FOUND") != fault_confirmed:
                # Never write a training label that contradicts the outcome already recorded on the ticket.
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Work order already closed with field_outcome={wo['field_outcome']}; label would contradict it",
                )
            thread_id = (
                await db.execute(
                    text("SELECT thread_id FROM agent_workflows WHERE work_order_id = CAST(:t AS uuid) AND status = 'DISPATCHED'"),
                    {"t": ticket_id},
                )
            ).scalar()

        label = 1 if fault_confirmed else 0
        if thread_id:
            graph = await self.graph()
            cfg = self._config(thread_id)
            snap = await graph.aget_state(cfg)
            if "closed_loop_verifier" in (snap.next or ()):
                await graph.aupdate_state(
                    cfg, {"lineman_feedback_text": notes, "verified_fault_label": label, "verified_by": verified_by}
                )
                try:
                    await graph.ainvoke(None, cfg)
                except BaseException as exc:
                    logger.exception("Closed-loop verification failed for %s", thread_id)
                    await asyncio.shield(self._mark_failed(thread_id, wo["dt_id"], "closed_loop_verifier", exc))
                    if not isinstance(exc, Exception):
                        raise
                    raise HTTPException(status_code=500, detail=f"Verification failed: {exc}") from exc
                state = await self._snapshot(thread_id)
                return {"ticket_id": ticket_id, "thread_id": thread_id, "label": label,
                        "ground_truth_label_id": state.get("ground_truth_label_id"), "workflow_status": state.get("workflow_status")}

        async with AsyncSessionLocal() as db:
            parsed_fault = None
            if fault_confirmed and notes:
                from app.modules.nlp.signals import parse_note

                p = await run_in_threadpool(parse_note, notes)
                parsed_fault = p.fault_category if p.fault_category != "ROUTINE_OK" else None
            label_id = await tools.save_ground_truth_label(
                db, wo["dt_id"], ticket_id, label, fault_type=parsed_fault, notes=notes, verified_by=verified_by
            )
            await tools.audit(db, thread_id=f"ticket-{ticket_id}", dt_id=wo["dt_id"], node="closed_loop_verifier",
                              event_type="GROUND_TRUTH_SAVED", actor=verified_by, payload={"label": label, "label_id": label_id})
            await db.commit()
        return {"ticket_id": ticket_id, "thread_id": None, "label": label, "ground_truth_label_id": label_id,
                "workflow_status": "NO_AGENT_WORKFLOW"}

    # ------------------------------------------------------------------ queries

    async def get_workflow(self, thread_id: str) -> dict[str, Any]:
        async with AsyncSessionLocal() as db:
            wf = (await db.execute(text("SELECT * FROM agent_workflows WHERE thread_id = :th"), {"th": thread_id})).mappings().first()
            if wf is None:
                raise HTTPException(status_code=404, detail="Workflow not found")
            trail = (
                await db.execute(
                    text("SELECT audit_id, node, event_type, actor, payload, created_at FROM agent_audit_logs "
                         "WHERE thread_id = :th ORDER BY audit_id"),
                    {"th": thread_id},
                )
            ).mappings().all()
        return {"workflow": dict(wf), "state": await self._snapshot(thread_id), "audit_trail": [dict(t) for t in trail]}

    # ------------------------------------------------------------------ authorization scope

    @staticmethod
    def _deny(detail: str) -> HTTPException:
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)

    def _check_subdivision(self, user: dict[str, Any], subdivision: str | None) -> None:
        if user.get("role") in GLOBAL_ROLES:
            return
        if user.get("role") == "SUBDIV_ENGINEER" and user.get("subdivision_code") and user["subdivision_code"] == subdivision:
            return
        raise self._deny("Transformer is outside your sub-division")

    async def authorize_dt(self, dt_id: str, user: dict[str, Any]) -> None:
        async with AsyncSessionLocal() as db:
            sub = (
                await db.execute(
                    text(
                        "SELECT f.subdivision_code FROM distribution_transformers dt "
                        "JOIN feeders f ON f.feeder_id = dt.feeder_id WHERE dt.dt_id = CAST(:d AS uuid)"
                    ),
                    {"d": dt_id},
                )
            ).scalar()
        if sub is None:
            raise HTTPException(status_code=404, detail="Distribution transformer not found")
        self._check_subdivision(user, sub)

    async def authorize_thread(self, thread_id: str, user: dict[str, Any]) -> None:
        async with AsyncSessionLocal() as db:
            dt_id = (await db.execute(text("SELECT dt_id::text FROM agent_workflows WHERE thread_id = :th"), {"th": thread_id})).scalar()
        if dt_id is None:
            raise HTTPException(status_code=404, detail="Workflow not found")
        await self.authorize_dt(dt_id, user)

    async def authorize_ticket(self, ticket_id: str, user: dict[str, Any]) -> None:
        """Linemen may only verify tickets assigned to their own crew; SDEs only within their sub-division."""
        async with AsyncSessionLocal() as db:
            wo = (
                await db.execute(
                    text(
                        "SELECT wo.dt_id::text AS dt_id, wo.assigned_crew_id::text AS crew_id FROM dispatch_work_orders wo "
                        "WHERE wo.order_id = CAST(:t AS uuid)"
                    ),
                    {"t": ticket_id},
                )
            ).mappings().first()
        if wo is None:
            raise HTTPException(status_code=404, detail="Work order (ticket) not found")
        if user.get("role") == "FIELD_LINEMAN":
            if not user.get("crew_id") or user["crew_id"] != wo["crew_id"]:
                raise self._deny("Ticket is not assigned to your crew")
            return
        await self.authorize_dt(wo["dt_id"], user)

    async def list_workflows(
        self, status_filter: str | None, limit: int, subdivision_code: str | None = None
    ) -> list[dict[str, Any]]:
        async with AsyncSessionLocal() as db:
            rows = (
                await db.execute(
                    text(
                        """
                        SELECT aw.thread_id, aw.dt_id::text AS dt_id, dt.dt_code, aw.status, aw.trigger_source,
                               aw.risk_score, aw.work_order_id::text AS work_order_id, aw.sde_decision, aw.reviewer_id,
                               aw.summary, aw.created_at, aw.updated_at
                        FROM agent_workflows aw JOIN distribution_transformers dt ON dt.dt_id = aw.dt_id
                        JOIN feeders f ON f.feeder_id = dt.feeder_id
                        WHERE (CAST(:st AS text) IS NULL OR aw.status = CAST(:st AS text))
                          AND (CAST(:sub AS text) IS NULL OR f.subdivision_code = CAST(:sub AS text))
                        ORDER BY aw.created_at DESC LIMIT :lim
                        """
                    ),
                    {"st": status_filter, "lim": limit, "sub": subdivision_code},
                )
            ).mappings().all()
        return [dict(r) for r in rows]


agent_orchestrator = AgentOrchestrator()
