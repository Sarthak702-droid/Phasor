import io
import uuid

import pytest


@pytest.mark.asyncio
async def test_health_risk_benchmarks_and_lift_curve(api_client):
    res = await api_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["timescaledb_postgis"] is True
    assert body["redis"] is True

    bench = await api_client.get("/api/v1/risk/benchmarks")
    assert bench.status_code == 200
    runs = bench.json()
    assert len(runs) >= 1
    assert runs[0]["recall_at_top_10_pct"] >= runs[0]["baseline_age_recall_at_10_pct"]
    assert runs[0]["lift_at_10_pct"] >= 3.0

    lift = await api_client.get("/api/v1/risk/lift-curve")
    assert lift.status_code == 200
    ldata = lift.json()
    assert len(ldata["lift_curve"]) == 10
    assert ldata["lift_curve"][0]["top_pct"] == 10


@pytest.mark.asyncio
async def test_auth_login_rbac_and_audit_logs(api_client):
    bad = await api_client.post(
        "/api/v1/auth/login", json={"username": "ae_bbsr_east", "password": "wrong"}
    )
    assert bad.status_code == 401

    ok = await api_client.post(
        "/api/v1/auth/login", json={"username": "ae_bbsr_east", "password": "phasor123"}
    )
    assert ok.status_code == 200
    auth_body = ok.json()
    assert auth_body["user"]["role"] == "SUBDIV_ENGINEER"
    token = auth_body["access_token"]

    me = await api_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "ae_bbsr_east"

    logs = await api_client.get("/api/v1/auth/audit-logs?limit=20")
    assert logs.status_code == 200
    assert isinstance(logs.json(), list)


@pytest.mark.asyncio
async def test_ranked_queue_cache_drawer_and_multilang_brief(api_client):
    q1 = await api_client.get("/api/v1/dispatch/queue?subdivision_code=BBSR-EAST&limit=20")
    assert q1.status_code == 200
    d1 = q1.json()
    assert d1["total_matching"] >= 30
    assert len(d1["items"]) == 20

    # Second call MUST hit Redis ZSET cache
    q2 = await api_client.get("/api/v1/dispatch/queue?subdivision_code=BBSR-EAST&limit=20")
    assert q2.status_code == 200
    assert q2.json()["cache_hit"] is True

    # Search filter & 90d horizon sorting
    q_search = await api_client.get(
        "/api/v1/dispatch/queue?subdivision_code=BBSR-EAST&q=DT-042&horizon=90d"
    )
    assert q_search.status_code == 200
    assert any(x["dt_code"] == "DT-042" for x in q_search.json()["items"])

    top_dt = d1["items"][0]
    dt_id = top_dt["dt_id"]

    drawer = await api_client.get(f"/api/v1/dispatch/transformers/{dt_id}/drawer")
    assert drawer.status_code == 200
    dr = drawer.json()
    assert len(dr["asset"]["shap_drivers"]) >= 1
    assert len(dr["sparkline_30d"]) >= 10
    assert len(dr["work_notes_timeline"]) >= 1
    assert len(dr["auto_checklist"]) == 4
    assert len(dr["recommended_spares"]) >= 1

    # Multilingual Crew Briefs (English, Hindi, Odia)
    for lang in ("en", "hi", "or"):
        brief = await api_client.get(
            f"/api/v1/dispatch/transformers/{dt_id}/crew-brief?lang={lang}"
        )
        assert brief.status_code == 200
        bdata = brief.json()
        assert bdata["language"] == lang
        assert len(bdata["bullets"]) >= 1


@pytest.mark.asyncio
async def test_assets_crud_geojson_notes_and_route_opt(api_client):
    subs = await api_client.get("/api/v1/assets/subdivisions")
    assert subs.status_code == 200
    sub_codes = {s["subdivision_code"] for s in subs.json()}
    assert {"BBSR-EAST", "BBSR-NORTH", "CUTTACK-CENTRAL"}.issubset(sub_codes)

    feeders = await api_client.get("/api/v1/assets/feeders?subdivision_code=BBSR-EAST")
    assert feeders.status_code == 200
    assert len(feeders.json()) == 3

    geojson = await api_client.get("/api/v1/assets/feeders/geojson?subdivision_code=BBSR-EAST")
    assert geojson.status_code == 200
    gj = geojson.json()
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 3
    assert gj["features"][0]["geometry"]["type"] == "LineString"

    mp = await api_client.get("/api/v1/assets/map?subdivision_code=BBSR-EAST")
    assert mp.status_code == 200
    assert len(mp.json()) >= 30

    near = await api_client.get("/api/v1/assets/nearby?lat=20.355&lon=85.819&radius_km=8")
    assert near.status_code == 200
    assert len(near.json()) >= 1

    # Register new DT -> Pair IoT -> Add Hinglish Engineer Note -> Resolve Note
    suffix = uuid.uuid4().hex[:6].upper()
    new_dt = await api_client.post(
        "/api/v1/assets/transformers",
        json={
            "dt_code": f"DT-TEST-{suffix}",
            "feeder_code": "Patia-F04",
            "rated_kva": 100,
            "install_date": "2020-06-15",
            "winding_type": "AL",
            "lat": 20.3545,
            "lon": 85.8199,
            "location_label": "Test Pole KIIT",
        },
    )
    assert new_dt.status_code == 201
    new_dt_id = new_dt.json()["dt_id"]

    paired = await api_client.patch(
        f"/api/v1/assets/transformers/{new_dt_id}/pair-iot",
        json={"iot_node_id": f"ESP32-TEST-{suffix}"},
    )
    assert paired.status_code == 200
    assert paired.json()["iot_node_id"] == f"ESP32-TEST-{suffix}"

    note = await api_client.post(
        f"/api/v1/assets/transformers/{new_dt_id}/notes",
        json={"raw_work_note": "Oil tapak raha hai, HT jumper loose", "is_failure_event": False},
    )
    assert note.status_code == 201
    log_id = note.json()["log_id"]
    assert "oil_leak" in note.json()["fault_categories"]
    assert "jumper_loose" in note.json()["fault_categories"]

    resolved = await api_client.patch(f"/api/v1/assets/notes/{log_id}/resolve")
    assert resolved.status_code == 200
    assert resolved.json()["is_resolved"] is True

    route = await api_client.post(
        "/api/v1/dispatch/route-optimize",
        json={"subdivision_code": "BBSR-EAST", "top_k": 5},
    )
    assert route.status_code == 200
    rdata = route.json()
    assert rdata["total_distance_km"] <= rdata["naive_distance_km"]
    assert len(rdata["ordered_waypoints"]) == 6


@pytest.mark.asyncio
async def test_work_order_lifecycle_batch_sync_photos_and_cancel(api_client):
    q = await api_client.get("/api/v1/dispatch/queue?subdivision_code=BBSR-NORTH&limit=10")
    assert q.status_code == 200
    candidates = [x for x in q.json()["items"] if x["active_order_id"] is None]
    assert len(candidates) >= 2

    crews = (await api_client.get("/api/v1/assets/crews?subdivision_code=BBSR-NORTH")).json()
    assert len(crews) >= 1
    crew_id = crews[0]["crew_id"]

    # 1. Dispatch Work Order #1 (with WhatsApp/Telegram deep links)
    wo1_res = await api_client.post(
        "/api/v1/dispatch/work-orders",
        json={"dt_id": candidates[0]["dt_id"], "assigned_crew_id": crew_id, "dispatched_by": "ae_bbsr_north"},
    )
    assert wo1_res.status_code == 201
    wo1 = wo1_res.json()
    order1_id = wo1["order_id"]
    assert len(wo1["notifications"]) == 2
    assert {n["channel"] for n in wo1["notifications"]} == {"WHATSAPP", "TELEGRAM"}

    # 2. List & Detail & Crew PWA Assignments
    wo_list = await api_client.get("/api/v1/dispatch/work-orders?subdivision_code=BBSR-NORTH")
    assert wo_list.status_code == 200
    assert any(o["order_id"] == order1_id for o in wo_list.json())

    assigns = await api_client.get(f"/api/v1/dispatch/field/crew/{crew_id}/assignments")
    assert assigns.status_code == 200
    assert any(a["order_id"] == order1_id for a in assigns.json()["assignments"])

    # 3. Upload & Download Photo Evidence
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRtest-photo-bytes"
    up_photo = await api_client.post(
        "/api/v1/dispatch/field/photos",
        data={"order_id": order1_id, "caption": "Bushing spark fixed"},
        files={"file": ("bushing.png", io.BytesIO(fake_png), "image/png")},
    )
    assert up_photo.status_code == 201
    photo_id = up_photo.json()["photo_id"]

    dl_photo = await api_client.get(f"/api/v1/dispatch/field/photos/{photo_id}")
    assert dl_photo.status_code == 200
    assert dl_photo.content == fake_png

    # 4. Offline Batch Sync (IN_PROGRESS -> VERIFIED_CLOSED)
    batch = await api_client.post(
        "/api/v1/dispatch/field/sync-batch",
        json={
            "items": [
                {
                    "client_mutation_id": f"mut-start-{uuid.uuid4().hex[:8]}",
                    "payload": {"order_id": order1_id, "target_status": "IN_PROGRESS"},
                },
                {
                    "client_mutation_id": f"mut-close-{uuid.uuid4().hex[:8]}",
                    "payload": {
                        "order_id": order1_id,
                        "target_status": "VERIFIED_CLOSED",
                        "field_outcome": "PREVENTED",
                        "lineman_notes": "HT jumper clamp replaced, oil topped up",
                    },
                },
            ]
        },
    )
    assert batch.status_code == 200
    assert batch.json()["processed"] == 2
    assert batch.json()["results"][1]["result"]["status"] == "VERIFIED_CLOSED"

    detail = await api_client.get(f"/api/v1/dispatch/work-orders/{order1_id}")
    assert detail.status_code == 200
    assert len(detail.json()["photos"]) == 1

    # 5. Dispatch Work Order #2 and Cancel it
    wo2_res = await api_client.post(
        "/api/v1/dispatch/work-orders",
        json={"dt_id": candidates[1]["dt_id"], "assigned_crew_id": crew_id},
    )
    assert wo2_res.status_code == 201
    order2_id = wo2_res.json()["order_id"]

    cancel_res = await api_client.post(
        f"/api/v1/dispatch/work-orders/{order2_id}/cancel",
        json={"reason": "Crew reassigned to emergency feeder trip", "actor": "ae_bbsr_north"},
    )
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "CANCELLED"


@pytest.mark.asyncio
async def test_nlp_and_csv_ingestion_preview_quarantine(api_client):
    nlp_res = await api_client.post(
        "/api/v1/nlp/parse",
        json={"raw_work_note": "Tel tapak raha hai gasket se aur HT fuse uda raat ko"},
    )
    assert nlp_res.status_code == 200
    ndata = nlp_res.json()
    assert "oil_leak" in ndata["fault_categories"]
    assert "ht_fuse" in ndata["fault_categories"]
    assert len(ndata["embedding_pca8"]) == 8

    tax = await api_client.get("/api/v1/nlp/taxonomy")
    assert tax.status_code == 200
    assert len(tax.json()["categories"]) == 12

    tmpl = await api_client.get("/api/v1/ingestion/templates/maintenance_notes")
    assert tmpl.status_code == 200
    assert "dt_code,logged_at,raw_work_note" in tmpl.text

    csv_data = (
        b"dt_code,logged_at,raw_work_note,is_failure_event\n"
        b"DT-042,2026-12-09T10:00:00Z,Tel tapak raha hai bushing se,false\n"
        b"UNKNOWN-999,2026-12-09T10:00:00Z,Bad DT code row,false\n"
        b"DT-118,2026-12-09T11:00:00Z,,false\n"
    )

    prev = await api_client.post(
        "/api/v1/ingestion/preview/maintenance_notes",
        files={"file": ("notes_preview.csv", io.BytesIO(csv_data), "text/csv")},
    )
    assert prev.status_code == 200
    pdata = prev.json()
    assert pdata["estimated_rows"] == 3
    assert pdata["schema_valid"] is True

    up = await api_client.post(
        "/api/v1/ingestion/upload/maintenance_notes?trigger_rescore=false",
        files={"file": ("notes_batch.csv", io.BytesIO(csv_data), "text/csv")},
    )
    assert up.status_code == 202
    job = up.json()
    assert job["total_rows"] == 3
    assert job["accepted_rows"] == 1
    assert job["quarantined_rows"] == 2
    assert job["status"] == "PARTIAL_SUCCESS"

    q_res = await api_client.get(f"/api/v1/ingestion/jobs/{job['job_id']}/quarantine")
    assert q_res.status_code == 200
    assert len(q_res.json()) == 2

    jobs_list = await api_client.get("/api/v1/ingestion/jobs")
    assert jobs_list.status_code == 200
    assert any(j["job_id"] == job["job_id"] for j in jobs_list.json())


@pytest.mark.asyncio
async def test_iot_nodes_stream_history_breach_and_alerts(api_client):
    nodes = await api_client.get("/api/v1/iot/nodes?subdivision_code=BBSR-EAST")
    assert nodes.status_code == 200
    assert len(nodes.json()) >= 4
    node = next(n for n in nodes.json() if n["iot_node_id"] == "ESP32-BBSR-089")

    # Telemetry without a device token is rejected (no anonymous spoofing).
    anon = await api_client.post("/api/v1/iot/telemetry", headers={"Authorization": ""},
                                 json={"iot_node_id": "ESP32-BBSR-089", "load_kva": 1.0})
    assert anon.status_code in (401, 422)
    minted = await api_client.post("/api/v1/auth/iot-token", json={"dt_id": node["dt_id"], "ttl_days": 1})
    assert minted.status_code == 200, minted.text
    device = {"Authorization": f"Bearer {minted.json()['access_token']}"}

    res = await api_client.post(
        "/api/v1/iot/telemetry",
        headers=device,
        json={
            "iot_node_id": "ESP32-BBSR-089",
            "load_kva": 285.0,  # 114% on 250 kVA unit -> severe breach!
            "i_r": 420.0,
            "i_y": 310.0,
            "i_b": 295.0,
            "oil_temp_c": 89.5,
            "oil_level_pct": 58.0,
            "vibration_rms": 2.4,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["breach_triggered"] is True
    assert body["promoted_rank_1"] is True
    dt_id = body["dt_id"]

    hist = await api_client.get(f"/api/v1/iot/nodes/{dt_id}/stream-history?limit=15")
    assert hist.status_code == 200
    assert len(hist.json()) >= 5

    alerts = await api_client.get("/api/v1/iot/alerts?unacknowledged_only=true")
    assert alerts.status_code == 200
    alist = alerts.json()
    assert len(alist) >= 1
    alert_id = alist[0]["alert_id"]

    ack = await api_client.post(f"/api/v1/iot/alerts/{alert_id}/acknowledge?actor=ae_bbsr_east")
    assert ack.status_code == 200
    assert ack.json()["acknowledged"] is True


@pytest.mark.asyncio
async def test_executive_roi_and_subdivision_heatmap(api_client):
    roi = await api_client.get("/api/v1/dispatch/analytics/roi")
    assert roi.status_code == 200
    data = roi.json()
    assert data["summary"]["total_dts"] >= 45
    assert data["summary"]["burnouts_prevented"] >= 2
    assert data["summary"]["verified_avoided_spend_inr"] > 0
    assert len(data["vendor_audit"]) >= 3

    heatmap = await api_client.get("/api/v1/dispatch/analytics/subdivisions")
    assert heatmap.status_code == 200
    hdata = heatmap.json()
    assert len(hdata) >= 3
    assert {h["subdivision_code"] for h in hdata}.issuperset(
        {"BBSR-EAST", "BBSR-NORTH", "CUTTACK-CENTRAL"}
    )


@pytest.mark.asyncio
async def test_split_auth_iot_m2m_and_sensor_quarantine_and_oil_theft(api_client):
    # 1. Human Engineer logs in, Lineman logs in
    ae_login = await api_client.post(
        "/api/v1/auth/login", json={"username": "ae_bbsr_east", "password": "phasor123"}
    )
    assert ae_login.status_code == 200
    ae_token = ae_login.json()["access_token"]

    lineman_login = await api_client.post(
        "/api/v1/auth/login", json={"username": "lineman_01", "password": "phasor123"}
    )
    assert lineman_login.status_code == 200
    lineman_token = lineman_login.json()["access_token"]

    # Pick DT-042 (ESP32-BBSR-042)
    nodes = (await api_client.get("/api/v1/iot/nodes?subdivision_code=BBSR-EAST")).json()
    dt042 = next(n for n in nodes if n["iot_node_id"] == "ESP32-BBSR-042")

    # Lineman cannot mint IoT M2M hardware tokens (403 RBAC check)
    denied = await api_client.post(
        "/api/v1/auth/iot-token",
        json={"dt_id": dt042["dt_id"], "ttl_days": 7},
        headers={"Authorization": f"Bearer {lineman_token}"},
    )
    assert denied.status_code == 403

    # Engineer mints per-DT scoped M2M token for ESP32-BBSR-042
    minted = await api_client.post(
        "/api/v1/auth/iot-token",
        json={"dt_id": dt042["dt_id"], "ttl_days": 7},
        headers={"Authorization": f"Bearer {ae_token}"},
    )
    assert minted.status_code == 200
    m2m_token = minted.json()["access_token"]

    # M2M token CANNOT call Human RBAC endpoint (/auth/me -> 403)
    bad_human = await api_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {m2m_token}"})
    assert bad_human.status_code == 403

    # Human token CANNOT spoof IoT telemetry endpoint (/iot/telemetry -> 403)
    bad_iot = await api_client.post(
        "/api/v1/iot/telemetry",
        json={"iot_node_id": "ESP32-BBSR-042", "load_kva": 60.0, "i_r": 90, "i_y": 90, "i_b": 90},
        headers={"Authorization": f"Bearer {ae_token}"},
    )
    assert bad_iot.status_code == 403

    # Scoped M2M token CANNOT spoof ANOTHER DT (ESP32-BBSR-118 -> 403)
    cross_dt = await api_client.post(
        "/api/v1/iot/telemetry",
        json={"iot_node_id": "ESP32-BBSR-118", "load_kva": 60.0, "i_r": 90, "i_y": 90, "i_b": 90},
        headers={"Authorization": f"Bearer {m2m_token}"},
    )
    assert cross_dt.status_code == 403

    # 2. DS18B20 -127C Sensor Disconnect Fault -> Quarantined, NOT promoted!
    fault_res = await api_client.post(
        "/api/v1/iot/telemetry",
        json={
            "iot_node_id": "ESP32-BBSR-042",
            "load_kva": 55.0,
            "i_r": 80.0,
            "i_y": 78.0,
            "i_b": 79.0,
            "oil_temp_c": -127.0,
            "oil_level_pct": 85.0,
        },
        headers={"Authorization": f"Bearer {m2m_token}"},
    )
    assert fault_res.status_code == 200
    fdata = fault_res.json()
    assert fdata["status"] == "quarantined_sensor_fault"
    assert fdata["sensor_fault_flag"] is True
    assert "DS18B20_DISCONNECT_-127C" in fdata["sensor_fault_reason"]
    assert fdata["breach_triggered"] is False
    assert fdata["promoted_rank_1"] is False

    # 3. Valid M2M Baseline then >10% 60s Rapid Oil Drop -> Theft/Rupture Alert!
    p1 = await api_client.post(
        "/api/v1/iot/telemetry",
        json={
            "iot_node_id": "ESP32-BBSR-042",
            "load_kva": 58.0,
            "i_r": 82.0,
            "i_y": 80.0,
            "i_b": 81.0,
            "oil_temp_c": 52.0,
            "oil_level_pct": 92.0,
        },
        headers={"Authorization": f"Bearer {m2m_token}"},
    )
    assert p1.status_code == 200

    p2 = await api_client.post(
        "/api/v1/iot/telemetry",
        json={
            "iot_node_id": "ESP32-BBSR-042",
            "load_kva": 59.0,
            "i_r": 83.0,
            "i_y": 81.0,
            "i_b": 82.0,
            "oil_temp_c": 54.0,
            "oil_level_pct": 74.0,
        },
        headers={"Authorization": f"Bearer {m2m_token}"},
    )
    assert p2.status_code == 200
    p2_body = p2.json()
    assert p2_body["rapid_oil_drop_60s"] is True
    assert p2_body["breach_triggered"] is True
    assert p2_body["promoted_rank_1"] is True


@pytest.mark.asyncio
async def test_mdms_is15959_adapter_async_202_and_token_bucket(api_client):
    from app.core.dsa.rate_limiter import TokenBucketRateLimiter

    # 1. DISCOM IS 15959 MDMS Adapter Upload
    mdms_csv = (
        b"DTR_CODE,DATE_TIME,KVA_TOT,IR,IY,IB,OTI_TEMP,OIL_LVL\n"
        b"DT-042,2026-12-10T10:15:00Z,91.5,142.0,124.0,119.0,74.2,86.0\n"
        b"DT-042,2026-12-10T10:30:00Z,88.0,136.0,121.0,118.0,-127.0,86.0\n"
    )
    up = await api_client.post(
        "/api/v1/ingestion/upload/mdms_is15959?trigger_rescore=true",
        files={"file": ("mdms_export.csv", io.BytesIO(mdms_csv), "text/csv")},
    )
    assert up.status_code == 202
    job = up.json()
    assert job["accepted_rows"] == 1
    assert job["quarantined_rows"] == 1
    assert job["summary_json"]["adapter"] == "DiscomIS15959MdmsAdapter"

    # 2. Async Producer-Consumer 202 Accepted ML Queue + ProcessPoolExecutor sync scoring
    q_ml = await api_client.post("/api/v1/risk/score-batch?subdivision_code=CUTTACK-CENTRAL&async_mode=true")
    assert q_ml.status_code == 202
    assert q_ml.json()["status"] == "accepted_queued"
    assert q_ml.json()["stream_job_id"] is not None

    sync_ml = await api_client.post("/api/v1/risk/score-batch?subdivision_code=CUTTACK-CENTRAL&async_mode=false")
    assert sync_ml.status_code == 200
    assert sync_ml.json()["scored_count"] >= 8

    # 3. Token Bucket Rate Limiter burst & throttle verification
    subj = f"test-tb-{uuid.uuid4().hex[:8]}"
    allowed1, rem1 = await TokenBucketRateLimiter.consume(subj, capacity=2, refill_per_sec=0.01)
    allowed2, rem2 = await TokenBucketRateLimiter.consume(subj, capacity=2, refill_per_sec=0.01)
    allowed3, rem3 = await TokenBucketRateLimiter.consume(subj, capacity=2, refill_per_sec=0.01)
    assert allowed1 is True and rem1 == 1
    assert allowed2 is True and rem2 == 0
    assert allowed3 is False and rem3 == 0
