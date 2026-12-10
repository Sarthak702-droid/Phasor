"""
End-to-end smoke test of spec §7 Phase 5 against the running stack (no HTTP server needed):
priority queue -> agent triage (pauses at HITL gate) -> SDE approve -> work order -> lineman verify -> label.

    cd backend && python scripts/smoke_agent_e2e.py            # uses LLM settings from .env.example
    LLM_PROVIDER=none python scripts/smoke_agent_e2e.py         # deterministic path only
"""

import asyncio
import time

from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.db.session import SyncSessionLocal
from app.main import app


async def main() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://smoke", timeout=900) as c:
        login = await c.post("/api/v1/auth/login", json={"username": "ops_head", "password": "phasor123"})
        login.raise_for_status()
        c.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
        q = (await c.get("/api/v1/transformers/priority-queue?limit=50")).json()
        if not q["items"]:
            await c.post("/api/v1/risk/score-batch")
            q = (await c.get("/api/v1/transformers/priority-queue?limit=50")).json()
        print(f"priority queue via {q['source']} in {q['latency_ms']} ms")
        wos = (await c.get("/api/v1/dispatch/work-orders?limit=200")).json()
        wos = wos if isinstance(wos, list) else wos.get("items", [])
        busy = {w["dt_id"] for w in wos if w["status"] in ("OPEN", "DISPATCHED", "IN_PROGRESS")}
        busy |= {w["dt_id"] for w in (await c.get("/api/v1/workflows?status=AWAITING_SDE_APPROVAL")).json()}
        target = next(x for x in q["items"] if x["dt_id"] not in busy)
        print(f"target {target['dt_code']} risk={target['risk_score']} tier={target['risk_tier']}")

        t = time.time()
        r = await c.post(f"/api/v1/agents/triage/{target['dt_id']}")
        s = r.json()
        print(f"triage HTTP {r.status_code} in {time.time() - t:.1f}s")
        if r.status_code != 200:
            print(s)
            return
        print(f"  paused_for_hitl={s['paused_for_hitl']} work_order={s['work_order_id']} status={s['workflow_status']}")
        print(f"  suspected_fault={s['suspected_fault']} llm_used={s['llm_used']} guardrails={s['guardrail_events']}")
        print(f"  brief: {s['diagnostic_brief']}")
        print(f"  weather: {s['weather_window_status']}")
        print(f"  citations: {s['sop_citations']}")
        for line in s["inspection_checklist"]:
            print(f"   - {line}")

        d = (await c.post(f"/api/v1/workflows/{s['thread_id']}/decision",
                          json={"decision": "approve"})).json()
        print(f"approve -> {d['workflow_status']} work_order={d['work_order_id']}")
        v = (await c.post(f"/api/v1/field/verify/{d['work_order_id']}",
                          json={"fault_confirmed": True, "notes": "HT bushing se oil tapak raha, gasket replaced"})).json()
        print(f"field verify -> {v}")
        wf = (await c.get(f"/api/v1/workflows/{s['thread_id']}")).json()
        print("audit trail:", [a["event_type"] for a in wf["audit_trail"]])
        # Smoke data must not become retraining ground truth.
        with SyncSessionLocal() as sdb:
            sdb.execute(text("DELETE FROM dt_fault_history WHERE work_order_id = CAST(:w AS uuid)"), {"w": d["work_order_id"]})
            sdb.commit()
        print("removed smoke ground-truth label from dt_fault_history")


if __name__ == "__main__":
    asyncio.run(main())
