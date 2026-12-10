import math
import random
import uuid
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.models import (
    Crew,
    DispatchWorkOrder,
    DistributionTransformer,
    DtLoadingTelemetry,
    IoTAlertEvent,
    MaintenanceLog,
    RepairVendor,
    RiskPrediction,
    Subdivision,
    UserAccount,
)
from app.db.redis_client import redis_manager
from app.db.session import SyncSessionLocal
from app.modules.auth.service import AuthService
from app.modules.nlp.service import nlp_service
from app.modules.risk_ml.service import RiskScoringService


FEEDER_ROUTES_WKT = {
    "Patia-F04": "LINESTRING(85.8120 20.3480, 85.8180 20.3540, 85.8195 20.3552, 85.8220 20.3510, 85.8275 20.3595)",
    "Rasulgarh-F02": "LINESTRING(85.8540 20.2890, 85.8620 20.2920, 85.8645 20.2938, 85.8705 20.2980)",
    "Khandagiri-F11": "LINESTRING(85.7790 20.2540, 85.7860 20.2580, 85.7885 20.2602, 85.7950 20.2650)",
    "Chandrasekharpur-F01": "LINESTRING(85.8050 20.3240, 85.8130 20.3290, 85.8210 20.3340)",
    "Mancheswar-F07": "LINESTRING(85.8420 20.3080, 85.8490 20.3140, 85.8560 20.3195)",
    "Badambadi-F03": "LINESTRING(85.8750 20.4560, 85.8820 20.4610, 85.8895 20.4660)",
    "Choudwar-F09": "LINESTRING(85.9100 20.5140, 85.9180 20.5190, 85.9255 20.5235)",
}


def _generate_dt_telemetry(
    rng: random.Random,
    now_utc: datetime,
    dt_id: uuid.UUID,
    kva: int,
    profile: str,
) -> list[dict]:
    rows: list[dict] = []
    for h_back in range(21 * 24, -1, -2):
        ts = now_utc - timedelta(hours=h_back)
        diurnal = 0.85 + 0.25 * math.sin((ts.hour - 8) * math.pi / 12.0)

        if profile == "CRITICAL_OIL":
            base_lp = 86.0 * diurnal + rng.uniform(2, 16)
            unbal_factor = 0.24
            oil_temp = 66.0 + 0.30 * base_lp + rng.uniform(2, 8)
            oil_lvl = 61.0
        elif profile == "CRITICAL_FUSE":
            base_lp = 82.0 * diurnal + rng.uniform(0, 15)
            unbal_factor = 0.20
            oil_temp = 56.0 + 0.28 * base_lp
            oil_lvl = 78.0
        elif profile == "HIGH_UNBAL":
            base_lp = 72.0 * diurnal + rng.uniform(0, 14)
            unbal_factor = 0.25
            oil_temp = 52.0 + 0.26 * base_lp
            oil_lvl = 84.0
        elif profile == "WATCH":
            base_lp = 66.0 * diurnal + rng.uniform(-4, 10)
            unbal_factor = 0.14
            oil_temp = 46.0 + 0.24 * base_lp
            oil_lvl = 88.0
        else:
            base_lp = 48.0 * diurnal + rng.uniform(-5, 8)
            unbal_factor = 0.06
            oil_temp = 40.0 + 0.20 * base_lp
            oil_lvl = 94.0

        load_pct = round(max(18.0, min(122.0, base_lp)), 2)
        load_kva = round(kva * load_pct / 100.0, 2)
        i_avg = (load_kva * 1000.0) / (1.732 * 415.0)
        i_r = round(i_avg * (1.0 + unbal_factor), 2)
        i_y = round(i_avg * (1.0 - unbal_factor * 0.4), 2)
        i_b = round(i_avg * (1.0 - unbal_factor * 0.6), 2)
        unbal_pct = round(
            max(abs(i_r - i_avg), abs(i_y - i_avg), abs(i_b - i_avg)) / max(i_avg, 1e-3) * 100.0,
            2,
        )

        rows.append(
            {
                "dt_id": dt_id,
                "ts": ts,
                "source": "CSV",
                "load_kva": load_kva,
                "load_pct": load_pct,
                "i_r": i_r,
                "i_y": i_y,
                "i_b": i_b,
                "phase_unbalance_pct": unbal_pct,
                "oil_temp_c": round(oil_temp, 2),
                "ambient_temp_c": 34.5,
                "oil_level_pct": oil_lvl,
                "is_anomaly": False,
            }
        )
    return rows


def _generate_dt_notes(
    now_utc: datetime,
    dt_id: uuid.UUID,
    vendor_id: uuid.UUID,
    profile: str,
) -> list[dict]:
    if profile == "CRITICAL_OIL":
        sample_notes = [
            (4, "DTR gasket se tel tapak raha hai, oil level low and humming sound at peak load", True),
            (18, "Oil seepage near conservator valve, pink gel in breather", False),
        ]
    elif profile == "CRITICAL_FUSE":
        sample_notes = [
            (3, "HT fuse uda raat ko peak load par, R phase jumper loose & terminal garam", True),
            (15, "Bushing spark observed during evening load, DO fuse blown", False),
        ]
    elif profile == "HIGH_UNBAL":
        sample_notes = [
            (5, "R phase heavy load due to kundi tapping, phase unbalance > 22% and neutral loose", False),
        ]
    elif profile == "WATCH":
        sample_notes = [
            (9, "Silica gel pink ho gaya, earthing weak near pole base", False),
        ]
    else:
        sample_notes = [
            (14, "Routine PM check OK, silica gel blue, R-Y-B balanced", False),
        ]

    out = []
    for days_ago, txt, is_fail in sample_notes:
        parsed = nlp_service.parse(txt)
        out.append(
            {
                "dt_id": dt_id,
                "logged_at": now_utc - timedelta(days=days_ago),
                "source": "CSV_IMPORT",
                "raw_work_note": txt,
                "normalized_note": parsed["normalized_note"],
                "nlp_fault_tags": parsed["nlp_fault_tags"],
                "fault_categories": parsed["fault_categories"],
                "severity_score": parsed["severity_score"],
                "embedding_pca8": parsed["embedding_pca8"],
                "repair_vendor_id": vendor_id,
                "is_failure_event": is_fail,
                "is_resolved": False,
                "note_hash": parsed["note_hash"],
            }
        )
    return out


def seed_demo_data() -> dict:
    rng = random.Random(2026)
    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    changes_made = False
    added_dts = 0
    added_telemetry = 0

    with SyncSessionLocal() as db:
        # ------------------------------------------------------------------
        # 1. Ensure Vendors exist
        # ------------------------------------------------------------------
        vendors_meta = [
            ("VND-KALINGA", "Kalinga Electrical Works Pvt Ltd", "+91-9437011220", 42, 9, 54.0),
            ("VND-ODISHA-TR", "Odisha Power Transformer Co.", "+91-9437022331", 68, 2, 91.5),
            ("VND-MAHANADI", "Mahanadi Winding & Repair", "+91-9437033442", 31, 4, 76.0),
        ]
        vendor_ids: dict[str, uuid.UUID] = {}
        for vcode, vname, vphone, trep, rfail, qscore in vendors_meta:
            existing_v = db.execute(
                select(RepairVendor).where(RepairVendor.vendor_code == vcode)
            ).scalar_one_or_none()
            if existing_v:
                vendor_ids[vcode] = existing_v.vendor_id
            else:
                vid = uuid.uuid4()
                vendor_ids[vcode] = vid
                db.add(
                    RepairVendor(
                        vendor_id=vid,
                        vendor_code=vcode,
                        name=vname,
                        contact_phone=vphone,
                        total_repairs=trep,
                        repeat_failures_90d=rfail,
                        quality_score=qscore,
                    )
                )
                changes_made = True
        db.flush()

        # ------------------------------------------------------------------
        # 2. Seed BBSR-EAST (Primary Hero Subdivision) if absent
        # ------------------------------------------------------------------
        bbsr_east = db.execute(
            select(Subdivision).where(Subdivision.subdivision_code == "BBSR-EAST")
        ).scalar_one_or_none()

        if bbsr_east is None:
            changes_made = True
            db.execute(
                text(
                    """
                    INSERT INTO subdivisions (subdivision_code, name, division_name, circle_zone, state_discom, depot_lat, depot_lon, depot_point)
                    VALUES ('BBSR-EAST', 'Bhubaneswar East Sub-Division', 'Bhubaneswar City Division-II', 'Bhubaneswar Circle', 'TPCODL',
                            20.3055, 85.8315, ST_SetSRID(ST_MakePoint(85.8315, 20.3055), 4326)::geography)
                    """
                )
            )

            feeders_meta = [
                ("Patia-F04", "11 kV Patia KIIT-Square Feeder", "Patia 33/11kV GSS", 20.3540, 85.8180),
                ("Rasulgarh-F02", "11 kV Rasulgarh Industrial Feeder", "Rasulgarh 33/11kV GSS", 20.2920, 85.8620),
                ("Khandagiri-F11", "11 kV Khandagiri Residential Feeder", "Khandagiri 33/11kV GSS", 20.2580, 85.7860),
            ]
            feeder_ids: dict[str, uuid.UUID] = {}
            for fcode, fname, gss, _, _ in feeders_meta:
                fid = uuid.uuid4()
                feeder_ids[fcode] = fid
                db.execute(
                    text(
                        """
                        INSERT INTO feeders (feeder_id, subdivision_code, feeder_code, feeder_name, voltage_kv, circle_zone, substation_name, route_geom)
                        VALUES (:fid, 'BBSR-EAST', :fcode, :fname, 11.0, 'Bhubaneswar Circle', :gss,
                                ST_GeomFromText(:wkt, 4326)::geography)
                        """
                    ),
                    {"fid": fid, "fcode": fcode, "fname": fname, "gss": gss, "wkt": FEEDER_ROUTES_WKT[fcode]},
                )

            crews_meta = [
                ("CREW-BBSR-01", "Ramesh Nayak", "+91-9861011101", "hi"),
                ("CREW-BBSR-02", "Bikash Mohanty", "+91-9861022202", "or"),
                ("CREW-BBSR-03", "Suresh Panda", "+91-9861033303", "hinglish"),
                ("CREW-BBSR-04", "Prakash Sahoo", "+91-9861044404", "hi"),
            ]
            for ccode, cname, cphone, clang in crews_meta:
                db.add(
                    Crew(
                        crew_id=uuid.uuid4(),
                        subdivision_code="BBSR-EAST",
                        crew_code=ccode,
                        lead_name=cname,
                        phone=cphone,
                        whatsapp_number=cphone,
                        current_lat=20.3055,
                        current_lon=85.8315,
                        is_available=True,
                        preferred_lang=clang,
                    )
                )
            db.flush()

            hero_specs = [
                ("DT-042", "Patia-F04", 100, 14, "AL", 20.3552, 85.8195, "Near KIIT Square Hospital Gate", "ESP32-BBSR-042", "VND-KALINGA", "CRITICAL_OIL"),
                ("DT-118", "Rasulgarh-F02", 160, 11, "AL", 20.2938, 85.8645, "Rasulgarh Ind. Estate Phase-2", "ESP32-BBSR-118", "VND-KALINGA", "CRITICAL_FUSE"),
                ("DT-205", "Khandagiri-F11", 100, 9, "AL", 20.2602, 85.7885, "Khandagiri Bari Chowk", "ESP32-BBSR-205", "VND-MAHANADI", "HIGH_UNBAL"),
                ("DT-089", "Patia-F04", 250, 4, "CU", 20.3510, 85.8220, "Infocity IT Park North", "ESP32-BBSR-089", "VND-ODISHA-TR", "HEALTHY"),
            ]
            for idx in range(32):
                fcode, _, _, base_lat, base_lon = feeders_meta[idx % 3]
                dt_code = f"DT-{301 + idx}"
                kva = rng.choice([63, 100, 160, 250])
                age_yrs = rng.randint(2, 18)
                winding = "AL" if rng.random() < 0.72 else "CU"
                lat = round(base_lat + rng.uniform(-0.018, 0.018), 6)
                lon = round(base_lon + rng.uniform(-0.018, 0.018), 6)
                vcode = rng.choice(list(vendor_ids.keys()))
                if idx < 4:
                    profile = "CRITICAL_FUSE" if idx % 2 == 0 else "HIGH_UNBAL"
                elif idx < 11:
                    profile = "WATCH"
                else:
                    profile = "HEALTHY"
                iot_node = f"ESP32-BBSR-{301 + idx}" if idx < 4 else None
                hero_specs.append((dt_code, fcode, kva, age_yrs, winding, lat, lon, f"{fcode} Pole #{idx + 12}", iot_node, vcode, profile))

            telemetry_batch: list[dict] = []
            notes_batch: list[dict] = []
            for dt_code, fcode, kva, age_yrs, winding, lat, lon, label, iot_node, vcode, profile in hero_specs:
                dt_id = uuid.uuid4()
                inst_date = date.today() - timedelta(days=int(age_yrs * 365))
                crit_w = 1.35 if dt_code == "DT-042" else (1.15 if kva >= 160 else 1.0)
                rep_cost = 280000.0 if kva <= 100 else (360000.0 if kva <= 160 else 440000.0)
                db.execute(
                    text(
                        """
                        INSERT INTO distribution_transformers
                            (dt_id, dt_code, feeder_id, rated_kva, install_date, winding_type,
                             last_repair_vendor_id, lat, lon, geo_point, status, iot_node_id,
                             replacement_cost_inr, criticality_weight, consumers_connected, location_label)
                        VALUES
                            (:dt_id, :dt_code, :fid, :kva, :inst_date, :winding,
                             :vid, :lat, :lon, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography, 'ACTIVE', :iot_node,
                             :rep_cost, :crit_w, :cons, :label)
                        """
                    ),
                    {
                        "dt_id": dt_id,
                        "dt_code": dt_code,
                        "fid": feeder_ids[fcode],
                        "kva": kva,
                        "inst_date": inst_date,
                        "winding": winding,
                        "vid": vendor_ids[vcode],
                        "lat": lat,
                        "lon": lon,
                        "iot_node": iot_node,
                        "rep_cost": rep_cost,
                        "crit_w": crit_w,
                        "cons": rng.randint(60, 180),
                        "label": label,
                    },
                )
                added_dts += 1
                telemetry_batch.extend(_generate_dt_telemetry(rng, now_utc, dt_id, kva, profile))
                notes_batch.extend(_generate_dt_notes(now_utc, dt_id, vendor_ids[vcode], profile))

            db.flush()
            for i in range(0, len(telemetry_batch), 2000):
                db.execute(
                    pg_insert(DtLoadingTelemetry)
                    .values(telemetry_batch[i : i + 2000])
                    .on_conflict_do_nothing(index_elements=["dt_id", "ts"])
                )
            db.execute(
                pg_insert(MaintenanceLog)
                .values(notes_batch)
                .on_conflict_do_nothing(constraint="uq_mlog_dedup")
            )
            added_telemetry += len(telemetry_batch)

        # ------------------------------------------------------------------
        # 3. Idempotently backfill feeder route_geom LineStrings
        # ------------------------------------------------------------------
        for fcode, wkt in FEEDER_ROUTES_WKT.items():
            res = db.execute(
                text(
                    """
                    UPDATE feeders
                    SET route_geom = ST_GeomFromText(:wkt, 4326)::geography
                    WHERE feeder_code = :fcode AND route_geom IS NULL
                    """
                ),
                {"wkt": wkt, "fcode": fcode},
            )
            if res.rowcount and res.rowcount > 0:
                changes_made = True

        # ------------------------------------------------------------------
        # 4. Seed Multi-Subdivision Fleet (BBSR-NORTH & CUTTACK-CENTRAL)
        # ------------------------------------------------------------------
        extra_subdivisions = [
            {
                "code": "BBSR-NORTH",
                "name": "Bhubaneswar North Sub-Division",
                "division": "Bhubaneswar City Division-I",
                "circle": "Bhubaneswar Circle",
                "lat": 20.3290,
                "lon": 85.8180,
                "feeders": [
                    ("Chandrasekharpur-F01", "11 kV Chandrasekharpur Feeder", "CSP 33/11kV GSS", 20.3290, 85.8130),
                    ("Mancheswar-F07", "11 kV Mancheswar Industrial Feeder", "Mancheswar 33/11kV GSS", 20.3140, 85.8490),
                ],
                "crews": [
                    ("CREW-NORTH-01", "Debasis Swain", "+91-9861055505", "or"),
                    ("CREW-NORTH-02", "Manoj Rout", "+91-9861066606", "hi"),
                ],
                "dt_prefix": "DT-N",
            },
            {
                "code": "CUTTACK-CENTRAL",
                "name": "Cuttack Central Sub-Division",
                "division": "Cuttack City Division",
                "circle": "Cuttack Circle",
                "lat": 20.4625,
                "lon": 85.8830,
                "feeders": [
                    ("Badambadi-F03", "11 kV Badambadi Commercial Feeder", "Badambadi 33/11kV GSS", 20.4610, 85.8820),
                    ("Choudwar-F09", "11 kV Choudwar Textile Feeder", "Choudwar 33/11kV GSS", 20.5190, 85.9180),
                ],
                "crews": [
                    ("CREW-CTC-01", "Santosh Behera", "+91-9861077707", "or"),
                    ("CREW-CTC-02", "Alok Das", "+91-9861088808", "hinglish"),
                ],
                "dt_prefix": "DT-C",
            },
        ]

        for sub in extra_subdivisions:
            sub_exists = db.execute(
                select(Subdivision).where(Subdivision.subdivision_code == sub["code"])
            ).scalar_one_or_none()
            if sub_exists is not None:
                continue

            changes_made = True
            db.execute(
                text(
                    """
                    INSERT INTO subdivisions (subdivision_code, name, division_name, circle_zone, state_discom, depot_lat, depot_lon, depot_point)
                    VALUES (:code, :name, :div, :circle, 'TPCODL', :lat, :lon,
                            ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography)
                    """
                ),
                {
                    "code": sub["code"],
                    "name": sub["name"],
                    "div": sub["division"],
                    "circle": sub["circle"],
                    "lat": sub["lat"],
                    "lon": sub["lon"],
                },
            )

            sub_feeders: dict[str, tuple[uuid.UUID, float, float]] = {}
            for fcode, fname, gss, flat, flon in sub["feeders"]:
                fid = uuid.uuid4()
                sub_feeders[fcode] = (fid, flat, flon)
                db.execute(
                    text(
                        """
                        INSERT INTO feeders (feeder_id, subdivision_code, feeder_code, feeder_name, voltage_kv, circle_zone, substation_name, route_geom)
                        VALUES (:fid, :sub, :fcode, :fname, 11.0, :circle, :gss,
                                ST_GeomFromText(:wkt, 4326)::geography)
                        """
                    ),
                    {
                        "fid": fid,
                        "sub": sub["code"],
                        "fcode": fcode,
                        "fname": fname,
                        "circle": sub["circle"],
                        "gss": gss,
                        "wkt": FEEDER_ROUTES_WKT[fcode],
                    },
                )

            for ccode, cname, cphone, clang in sub["crews"]:
                db.add(
                    Crew(
                        crew_id=uuid.uuid4(),
                        subdivision_code=sub["code"],
                        crew_code=ccode,
                        lead_name=cname,
                        phone=cphone,
                        whatsapp_number=cphone,
                        current_lat=sub["lat"],
                        current_lon=sub["lon"],
                        is_available=True,
                        preferred_lang=clang,
                    )
                )
            db.flush()

            profiles = ["CRITICAL_OIL", "CRITICAL_FUSE", "HIGH_UNBAL", "WATCH", "WATCH", "HEALTHY", "HEALTHY", "HEALTHY"]
            f_list = list(sub_feeders.keys())
            tel_batch: list[dict] = []
            note_batch: list[dict] = []
            for idx, prof in enumerate(profiles):
                fcode = f_list[idx % len(f_list)]
                fid, base_lat, base_lon = sub_feeders[fcode]
                dt_id = uuid.uuid4()
                dt_code = f"{sub['dt_prefix']}-{101 + idx}"
                kva = rng.choice([100, 160, 250])
                age_yrs = rng.randint(3, 16)
                winding = "AL" if idx < 5 else "CU"
                lat = round(base_lat + rng.uniform(-0.012, 0.012), 6)
                lon = round(base_lon + rng.uniform(-0.012, 0.012), 6)
                vcode = rng.choice(list(vendor_ids.keys()))
                iot_node = f"ESP32-{sub['dt_prefix']}-{101 + idx}" if idx < 2 else None

                db.execute(
                    text(
                        """
                        INSERT INTO distribution_transformers
                            (dt_id, dt_code, feeder_id, rated_kva, install_date, winding_type,
                             last_repair_vendor_id, lat, lon, geo_point, status, iot_node_id,
                             replacement_cost_inr, criticality_weight, consumers_connected, location_label)
                        VALUES
                            (:dt_id, :dt_code, :fid, :kva, :inst_date, :winding,
                             :vid, :lat, :lon, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography, 'ACTIVE', :iot_node,
                             :rep_cost, :crit_w, :cons, :label)
                        """
                    ),
                    {
                        "dt_id": dt_id,
                        "dt_code": dt_code,
                        "fid": fid,
                        "kva": kva,
                        "inst_date": date.today() - timedelta(days=age_yrs * 365),
                        "winding": winding,
                        "vid": vendor_ids[vcode],
                        "lat": lat,
                        "lon": lon,
                        "iot_node": iot_node,
                        "rep_cost": 320000.0 if kva >= 160 else 280000.0,
                        "crit_w": 1.2 if prof.startswith("CRITICAL") else 1.0,
                        "cons": rng.randint(70, 160),
                        "label": f"{fcode} Sector #{idx + 1}",
                    },
                )
                added_dts += 1
                tel_batch.extend(_generate_dt_telemetry(rng, now_utc, dt_id, kva, prof))
                note_batch.extend(_generate_dt_notes(now_utc, dt_id, vendor_ids[vcode], prof))

            db.flush()
            for i in range(0, len(tel_batch), 2000):
                db.execute(
                    pg_insert(DtLoadingTelemetry)
                    .values(tel_batch[i : i + 2000])
                    .on_conflict_do_nothing(index_elements=["dt_id", "ts"])
                )
            db.execute(
                pg_insert(MaintenanceLog)
                .values(note_batch)
                .on_conflict_do_nothing(constraint="uq_mlog_dedup")
            )
            added_telemetry += len(tel_batch)

        # ------------------------------------------------------------------
        # 5. Seed Demo User Accounts for all 4 RBAC Roles
        # ------------------------------------------------------------------
        crew1 = db.execute(select(Crew).where(Crew.crew_code == "CREW-BBSR-01")).scalar_one_or_none()
        demo_users = [
            ("ae_bbsr_east", "Ananya Mohapatra (AE)", "SUBDIV_ENGINEER", "BBSR-EAST", None),
            ("lineman_01", "Ramesh Nayak (Lineman)", "FIELD_LINEMAN", "BBSR-EAST", crew1.crew_id if crew1 else None),
            ("ops_head", "R.K. Patnaik (CE Ops)", "OPS_HEAD", None, None),
            ("data_admin", "Phasor Data Steward", "DATA_ADMIN", None, None),
        ]
        default_pw_hash = AuthService.hash_password("phasor123")
        for uname, fname, role, sub_code, cid in demo_users:
            u_exists = db.execute(select(UserAccount).where(UserAccount.username == uname)).scalar_one_or_none()
            if u_exists is None:
                db.add(
                    UserAccount(
                        username=uname,
                        full_name=fname,
                        role=role,
                        subdivision_code=sub_code,
                        crew_id=cid,
                        password_hash=default_pw_hash,
                        is_active=True,
                    )
                )
                changes_made = True

        # ------------------------------------------------------------------
        # 6. Seed Sample Historical Verified Work Orders & IoT Alerts
        # ------------------------------------------------------------------
        wo_count = db.execute(select(func.count()).select_from(DispatchWorkOrder)).scalar_one()
        if wo_count == 0 and crew1 is not None:
            sample_dts = db.execute(
                select(DistributionTransformer)
                .where(DistributionTransformer.dt_code.in_(["DT-305", "DT-306"]))
            ).scalars().all()
            for idx, sdt in enumerate(sample_dts):
                db.add(
                    DispatchWorkOrder(
                        dt_id=sdt.dt_id,
                        assigned_crew_id=crew1.crew_id,
                        priority_rank=idx + 4,
                        status="VERIFIED_CLOSED",
                        checklist_items=[
                            {"task": "Tighten HT jumper & clamp", "done": True},
                            {"task": "Top up transformer oil", "done": True},
                        ],
                        recommended_spares=["DO Fuse Kit", "Oil Gasket"],
                        field_outcome="PREVENTED" if idx == 0 else "FAULT_FOUND",
                        lineman_notes="Jumper clamp tightened and oil topped up before peak load",
                        dispatched_by="ae_bbsr_east",
                        dispatched_at=now_utc - timedelta(days=3),
                        started_at=now_utc - timedelta(days=3) + timedelta(hours=1),
                        closed_at=now_utc - timedelta(days=3) + timedelta(hours=3),
                        avoided_cost_verified_inr=float(sdt.replacement_cost_inr),
                    )
                )
            changes_made = True

        alert_count = db.execute(select(func.count()).select_from(IoTAlertEvent)).scalar_one()
        if alert_count == 0:
            dt042 = db.execute(
                select(DistributionTransformer).where(DistributionTransformer.dt_code == "DT-042")
            ).scalar_one_or_none()
            if dt042:
                db.add(
                    IoTAlertEvent(
                        dt_id=dt042.dt_id,
                        iot_node_id=dt042.iot_node_id or "ESP32-BBSR-042",
                        alert_type="OIL_TEMP_SPIKE_THERMAL_DECOUPLING",
                        severity="CRITICAL",
                        trigger_metrics={"oil_temp_c": 91.4, "load_pct": 103.5, "phase_unbalance_pct": 24.2},
                        acknowledged=False,
                    )
                )
                changes_made = True

        db.commit()

        # Check if any DT lacks latest risk prediction
        unscored_count = db.execute(
            text(
                """
                SELECT COUNT(*)
                FROM distribution_transformers dt
                LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
                WHERE rp.prediction_id IS NULL
                """
            )
        ).scalar_one()

    scoring_res = None
    if changes_made or unscored_count > 0:
        scoring_res = RiskScoringService._run_sync_scoring(subdivision_code=None, trigger_source="BATCH_ML")

    return {
        "status": "seeded" if (changes_made or unscored_count > 0) else "already_seeded",
        "added_dts": added_dts,
        "added_telemetry_rows": added_telemetry,
        "scoring": scoring_res,
    }


if __name__ == "__main__":
    import asyncio

    out = seed_demo_data()
    print("Seed result:", out)
    asyncio.run(redis_manager.invalidate_subdivision_queue())
