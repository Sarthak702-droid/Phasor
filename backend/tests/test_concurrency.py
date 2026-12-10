import asyncio
import uuid

import pytest


@pytest.mark.asyncio
async def test_acid_double_dispatch_prevention_and_offline_idempotency(api_client):
    # Pick an active DT without an active work order
    q = await api_client.get("/api/v1/dispatch/queue?subdivision_code=BBSR-EAST&limit=50")
    assert q.status_code == 200
    candidates = [x for x in q.json()["items"] if x["active_order_id"] is None]
    assert len(candidates) >= 1
    dt_id = candidates[1]["dt_id"]

    crews_res = await api_client.get("/api/v1/assets/crews?subdivision_code=BBSR-EAST")
    assert crews_res.status_code == 200
    crews = crews_res.json()
    assert len(crews) >= 2

    # Fire two concurrent dispatch requests for the SAME transformer!
    r1_coro = api_client.post(
        "/api/v1/dispatch/work-orders",
        json={"dt_id": dt_id, "assigned_crew_id": crews[0]["crew_id"], "dispatched_by": "AE-1"},
    )
    r2_coro = api_client.post(
        "/api/v1/dispatch/work-orders",
        json={"dt_id": dt_id, "assigned_crew_id": crews[1]["crew_id"], "dispatched_by": "AE-2"},
    )
    res1, res2 = await asyncio.gather(r1_coro, r2_coro)
    statuses = sorted([res1.status_code, res2.status_code])
    assert statuses == [201, 409], f"Expected [201, 409], got {statuses}"

    created_wo = res1.json() if res1.status_code == 201 else res2.json()
    order_id = created_wo["order_id"]

    # Offline-First Lineman PWA sync with Idempotency-Key
    idem_key = f"pwa-sync-{uuid.uuid4().hex}"
    sync_payload = {
        "order_id": order_id,
        "target_status": "VERIFIED_CLOSED",
        "field_outcome": "PREVENTED",
        "lineman_notes": "Gasket tight kiya aur 20L dielectric oil top-up complete",
        "lineman_voice_lang": "hinglish",
        "checklist_items": created_wo["checklist_items"],
    }

    s1 = await api_client.post(
        "/api/v1/dispatch/field/sync",
        json=sync_payload,
        headers={"Idempotency-Key": idem_key},
    )
    assert s1.status_code == 200
    assert s1.json()["status"] == "VERIFIED_CLOSED"
    assert s1.json()["field_outcome"] == "PREVENTED"

    # Retry identical request with same Idempotency-Key (simulating patchy 2G retry)
    s2 = await api_client.post(
        "/api/v1/dispatch/field/sync",
        json=sync_payload,
        headers={"Idempotency-Key": idem_key},
    )
    assert s2.status_code == 200
    assert s2.json()["version"] == s1.json()["version"]

    # Reusing same Idempotency-Key with DIFFERENT payload must return 409 Conflict
    s3 = await api_client.post(
        "/api/v1/dispatch/field/sync",
        json={**sync_payload, "lineman_notes": "Tampered payload"},
        headers={"Idempotency-Key": idem_key},
    )
    assert s3.status_code == 409
