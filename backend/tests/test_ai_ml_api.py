"""
Live-stack verification of spec §7 (requires TimescaleDB + Redis from docker-compose, seeded fleet).
The LLM is disabled here so the deterministic, guard-railed path is what gets asserted.
"""

import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    monkeypatch.setattr(get_settings(), "LLM_PROVIDER", "none")


async def _ensure_scored(api_client) -> list[dict]:
    q = (await api_client.get("/api/v1/transformers/priority-queue?limit=100")).json()
    if not q["items"]:
        r = await api_client.post("/api/v1/risk/score-batch")
        assert r.status_code == 200
        q = (await api_client.get("/api/v1/transformers/priority-queue?limit=100")).json()
    return q["items"]


async def test_nlp_signal_endpoint(api_client):
    r = await api_client.post("/api/v1/nlp/signal", json={"note_text": "HT bushing se oil tapak raha"})
    body = r.json()
    assert r.status_code == 200
    assert body["fault_category"] == "OIL_LEAK" and body["nlp_severity_score"] >= 0.75


async def test_priority_queue_ranked_and_fast(api_client):
    items = await _ensure_scored(api_client)
    assert items, "fleet must be scored"
    r = await api_client.get("/api/v1/transformers/priority-queue?limit=20")
    body = r.json()
    assert body["source"] == "redis"
    assert body["latency_ms"] < 50.0
    scores = [i["risk_score"] for i in body["items"]]
    assert scores == sorted(scores, reverse=True)
    assert {"dt_id", "risk_score", "risk_tier", "days_to_failure", "top_driver"} <= set(body["items"][0])


async def test_evidence_has_shap_top5(api_client):
    items = await _ensure_scored(api_client)
    r = await api_client.get(f"/api/v1/transformers/{items[0]['dt_id']}/evidence")
    ev = r.json()
    assert r.status_code == 200
    assert len(ev["shap_explanations"]) == 5
    assert {"feature", "impact", "value", "label"} <= set(ev["shap_explanations"][0])
    assert isinstance(ev["anomaly_flag"], bool) and ev["estimated_days_to_failure"] >= 1


async def test_model_card_reports_holdout_metrics(api_client):
    await _ensure_scored(api_client)
    card = (await api_client.get("/api/v1/risk/model-card")).json()
    assert card["holdout_30d"]["roc_auc"] > 0.85
    assert 0.5 < card["cox_concordance_index_holdout"] <= 1.0


async def test_sop_search_returns_cited_chunks(api_client):
    r = await api_client.get("/api/v1/knowledge/sop/search?fault_type=OIL_LEAK&kva_rating=100&k=3")
    chunks = r.json()
    assert r.status_code == 200 and chunks
    assert "OIL_LEAK" in chunks[0]["fault_tags"]


async def _pick_free_dt(api_client, headers) -> dict:
    items = await _ensure_scored(api_client)
    wos = (await api_client.get("/api/v1/dispatch/work-orders?limit=200")).json()
    wos = wos if isinstance(wos, list) else wos.get("items", [])
    busy = {w["dt_id"] for w in wos if w["status"] in ("OPEN", "DISPATCHED", "IN_PROGRESS")}
    open_wf = (await api_client.get("/api/v1/workflows?status=AWAITING_SDE_APPROVAL", headers=headers)).json()
    busy |= {w["dt_id"] for w in open_wf}
    return next(i for i in items if i["dt_id"] not in busy)


def _drop_test_label(work_order_id: str) -> None:
    """Keep pytest-generated ground truth out of the retraining set (dt_fault_history is a training input)."""
    from sqlalchemy import text

    from app.db.session import SyncSessionLocal

    with SyncSessionLocal() as s:
        s.execute(text("DELETE FROM dt_fault_history WHERE work_order_id = CAST(:w AS uuid)"), {"w": work_order_id})
        s.commit()


async def test_agent_routes_require_authorized_roles(api_client, anon_client, login_headers):
    from sqlalchemy import text

    from app.db.session import SyncSessionLocal

    # Every human-facing router rejects anonymous callers.
    for path in ("/api/v1/workflows", "/api/v1/transformers/priority-queue", "/api/v1/dispatch/work-orders",
                 "/api/v1/assets/crews", "/api/v1/iot/nodes", "/api/v1/auth/audit-logs"):
        assert (await anon_client.get(path)).status_code == 401, path
    assert (await anon_client.post("/api/v1/dispatch/work-orders", json={})).status_code == 401
    lineman = await login_headers(api_client, "lineman_01")
    sde = await login_headers(api_client, "ae_bbsr_east")
    with SyncSessionLocal() as s:
        other_dt = s.execute(
            text(
                "SELECT dt.dt_id::text FROM distribution_transformers dt JOIN feeders f ON f.feeder_id = dt.feeder_id "
                "WHERE f.subdivision_code <> 'BBSR-EAST' LIMIT 1"
            )
        ).scalar()
    # Linemen cannot start triage or approve dispatches; SDEs cannot act outside their sub-division.
    assert (await api_client.post(f"/api/v1/agents/triage/{other_dt}", headers=lineman)).status_code == 403
    assert (await api_client.post(f"/api/v1/agents/triage/{other_dt}", headers=sde)).status_code == 403
    r = await api_client.post("/api/v1/workflows/does-not-exist/decision", headers=lineman, json={"decision": "approve"})
    assert r.status_code == 403
    assert (await api_client.post("/api/v1/risk/retrain", headers=sde)).status_code == 403


async def test_hitl_gate_blocks_dispatch_until_approval_then_closes_loop(api_client, login_headers):
    ops = await login_headers(api_client, "ops_head")
    dt = await _pick_free_dt(api_client, ops)
    r = await api_client.post(f"/api/v1/agents/triage/{dt['dt_id']}", headers=ops)
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["paused_for_hitl"] is True and st["work_order_id"] is None
    assert st["sop_citations"] and all("[" in line for line in st["inspection_checklist"])

    # Zero work orders exist for this DT while paused at the gate.
    drawer = (await api_client.get(f"/api/v1/dispatch/transformers/{dt['dt_id']}/drawer")).json()
    assert drawer["active_work_order"] is None

    d = await api_client.post(f"/api/v1/workflows/{st['thread_id']}/decision", headers=ops, json={"decision": "approve"})
    assert d.status_code == 200, d.text
    dj = d.json()
    assert dj["workflow_status"] == "DISPATCHED" and dj["work_order_id"]
    assert dj["sde_reviewer_id"] == "ops_head"  # identity comes from the token, not the request body
    again = await api_client.post(f"/api/v1/workflows/{st['thread_id']}/decision", headers=ops, json={"decision": "approve"})
    assert again.status_code == 409

    try:
        v = await api_client.post(
            f"/api/v1/field/verify/{dj['work_order_id']}",
            headers=ops,
            json={"fault_confirmed": False, "notes": "Inspected, all ok, no abnormality"},
        )
        assert v.status_code == 200, v.text
        assert v.json()["label"] == 0 and v.json()["ground_truth_label_id"]

        wf = (await api_client.get(f"/api/v1/workflows/{st['thread_id']}", headers=ops)).json()
        events = [a["event_type"] for a in wf["audit_trail"]]
        assert wf["workflow"]["status"] == "CLOSED"
        for e in ("TRIAGE_STARTED", "SDE_APPROVE", "WORK_ORDER_CREATED", "GROUND_TRUTH_SAVED"):
            assert e in events
    finally:
        _drop_test_label(dj["work_order_id"])


async def test_hitl_reject_creates_no_work_order(api_client, login_headers):
    ops = await login_headers(api_client, "ops_head")
    dt = await _pick_free_dt(api_client, ops)
    st = (await api_client.post(f"/api/v1/agents/triage/{dt['dt_id']}", headers=ops)).json()
    d = await api_client.post(
        f"/api/v1/workflows/{st['thread_id']}/decision",
        headers=ops,
        json={"decision": "reject", "edits": {"reason": "Already inspected last week"}},
    )
    assert d.status_code == 200
    assert d.json()["workflow_status"] == "REJECTED" and d.json()["work_order_id"] is None
    drawer = (await api_client.get(f"/api/v1/dispatch/transformers/{dt['dt_id']}/drawer")).json()
    assert drawer["active_work_order"] is None
