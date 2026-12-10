import time
import urllib.parse
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.dsa.route_optimizer import CrewRouteOptimizer, Waypoint
from app.core.dsa.work_order_fsm import InvalidStateTransitionError, WorkOrderFSM
from app.core.events import DomainEvent, event_bus
from app.core.idempotency import IdempotencyService
from app.db.models import (
    Crew,
    DispatchNotification,
    DispatchWorkOrder,
    DistributionTransformer,
    MaintenanceLog,
    RiskPrediction,
    Subdivision,
    WorkOrderPhoto,
)
from app.db.redis_client import redis_manager
from app.modules.auth.service import AuditService
from app.modules.dispatch.checklist_generator import generate_smart_checklist
from app.modules.dispatch.schemas import (
    BatchFieldSyncRequest,
    DispatchCreateRequest,
    FieldSyncRequest,
)
from app.modules.nlp.service import nlp_service

settings = get_settings()

ODIA_PLAYBOOK_PREFIX = {
    "oil_leak": "ଟ୍ରାନ୍ସଫର୍ମର ଟ୍ୟାଙ୍କ ଓ ଗାସ୍କେଟ ତେଲ ଲିକ୍ ଯାଞ୍ଚ କରନ୍ତୁ ଏବଂ ତେଲ ଟପ୍-ଅପ୍ କରନ୍ତୁ",
    "ht_fuse": "୧୧ କେଭି ଏଚ୍.ଟି. ଫ୍ୟୁଜ୍ ବ୍ୟାରେଲ୍ ଯାଞ୍ଚ କରି ନୂଆ ଫ୍ୟୁଜ୍ ଲଗାନ୍ତୁ",
    "bushing_crack": "ଏଚ୍.ଭି./ଏଲ୍.ଭି. ବୁସିଂ ସଫା କରି ଫାଟ କିମ୍ବା ସ୍ପାର୍କ ଚିହ୍ନ ଦେଖନ୍ତୁ",
    "earthing_fail": "ଆର୍ଥିଂ ରେଜିଷ୍ଟାନ୍ସ (<୨ ଓମ୍) ଯାଞ୍ଚ କରି ନ୍ୟୁଟ୍ରାଲ୍ ଓ ବଡି ଆର୍ଥ ଟାଇଟ୍ କରନ୍ତୁ",
    "phase_unbalance": "R-Y-B ଫେଜ୍ କରେଣ୍ଟ୍ ମାପି ଅଧିକ ଲୋଡ୍ ଥିବା ଫେଜ୍ କୁ ବାଲାନ୍ସ କରନ୍ତୁ",
    "jumper_loose": "ଗରମ କିମ୍ବା ଢିଲା ଜମ୍ପର୍ ଓ ପି.ଜି. କ୍ଲାମ୍ପ ଟାଇଟ୍ କରନ୍ତୁ",
}


def _max_unbalance_pct(snapshot: dict[str, Any] | None) -> float:
    """Peak phase unbalance in percent from either the v1 or the v2 (IEEE physics) feature snapshot."""
    snap = snapshot or {}
    if snap.get("max_unbalance_30d") is not None:
        return float(snap["max_unbalance_30d"])
    return float(snap.get("unbalance_idx_p95_30d") or 0.0) * 100.0


class DispatchService:
    @staticmethod
    def _format_iot_status(iot_node_id: str | None, last_seen_epoch: float | None, now_epoch: float) -> tuple[bool, str]:
        if not iot_node_id:
            return False, "CSV / MDMS Baseline"
        if last_seen_epoch is None:
            return False, "ESP32 Registered · Using CSV baseline"
        age_sec = max(0, int(now_epoch - last_seen_epoch))
        if age_sec <= settings.IOT_OFFLINE_THRESHOLD_SECONDS:
            return True, f"Live ESP32 · {age_sec}s ago"
        mins = max(1, age_sec // 60)
        return False, f"Last seen {mins}m ago · Using CSV baseline"

    @classmethod
    async def get_ranked_queue(
        cls,
        db: AsyncSession,
        subdivision_code: str = "BBSR-EAST",
        risk_band: str | None = None,
        feeder_code: str | None = None,
        min_kva: int | None = None,
        iot_only: bool = False,
        search_q: str | None = None,
        horizon: str = "30d",
        limit: int = 50,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cache_hit = False
        rows = await redis_manager.get_cached_subdivision_queue(subdivision_code, limit=300)

        if rows is not None:
            cache_hit = True
        else:
            sql = text(
                """
                SELECT
                    dt.dt_id::text AS dt_id,
                    dt.dt_code,
                    dt.location_label,
                    f.subdivision_code,
                    f.feeder_code,
                    f.feeder_name,
                    dt.rated_kva,
                    dt.winding_type,
                    rp.prob_30d,
                    rp.prob_60d,
                    rp.prob_90d,
                    rp.rul_days_p50,
                    rp.risk_band,
                    rp.composite_priority_score,
                    rp.est_avoided_cost_inr::float AS est_avoided_cost_inr,
                    dt.iot_node_id,
                    EXTRACT(EPOCH FROM dt.iot_last_seen_at)::float AS iot_last_seen_epoch,
                    COALESCE(latest_tel.load_pct, 0.0) AS latest_load_pct,
                    COALESCE(latest_tel.phase_unbalance_pct, 0.0) AS phase_unbalance_pct,
                    (
                        SELECT ml.fault_categories[1]
                        FROM maintenance_logs ml
                        WHERE ml.dt_id = dt.dt_id AND array_length(ml.fault_categories, 1) > 0
                        ORDER BY ml.logged_at DESC
                        LIMIT 1
                    ) AS top_fault_tag,
                    wo.order_id::text AS active_order_id,
                    wo.status AS active_order_status
                FROM distribution_transformers dt
                JOIN feeders f ON f.feeder_id = dt.feeder_id
                JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
                LEFT JOIN LATERAL (
                    SELECT load_pct, phase_unbalance_pct
                    FROM dt_loading_telemetry t
                    WHERE t.dt_id = dt.dt_id
                    ORDER BY t.ts DESC
                    LIMIT 1
                ) latest_tel ON TRUE
                LEFT JOIN dispatch_work_orders wo ON wo.dt_id = dt.dt_id
                    AND wo.status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS')
                WHERE f.subdivision_code = :subdiv
                  AND dt.status != 'DECOMMISSIONED'
                ORDER BY rp.composite_priority_score DESC, rp.prob_30d DESC
                """
            )
            db_rows = (await db.execute(sql, {"subdiv": subdivision_code})).mappings().all()
            now_epoch = time.time()
            rows = []
            for idx, r in enumerate(db_rows, start=1):
                item = dict(r)
                hb_epoch = await redis_manager.get_iot_last_seen(item["dt_id"])
                eff_epoch = hb_epoch if hb_epoch is not None else item.pop("iot_last_seen_epoch", None)
                item.pop("iot_last_seen_epoch", None)
                iot_live, iot_label = cls._format_iot_status(item["iot_node_id"], eff_epoch, now_epoch)
                item["iot_live"] = iot_live
                item["iot_status_label"] = iot_label
                item["live_rank"] = idx
                rows.append(item)

            if rows:
                await redis_manager.cache_subdivision_queue(subdivision_code, rows)

        q_lower = search_q.strip().lower() if search_q else None
        filtered = []
        for item in rows:
            if risk_band and item["risk_band"] != risk_band:
                continue
            if feeder_code and item["feeder_code"] != feeder_code:
                continue
            if min_kva and item["rated_kva"] < min_kva:
                continue
            if iot_only and not item["iot_node_id"]:
                continue
            if q_lower:
                hay = f"{item['dt_code']} {item.get('location_label') or ''} {item.get('top_fault_tag') or ''}".lower()
                if q_lower not in hay:
                    continue
            filtered.append(item)

        if horizon == "60d":
            filtered.sort(key=lambda x: x["prob_60d"], reverse=True)
        elif horizon == "90d":
            filtered.sort(key=lambda x: x["prob_90d"], reverse=True)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "subdivision_code": subdivision_code,
            "horizon": horizon,
            "cache_hit": cache_hit,
            "query_ms": elapsed_ms,
            "total_matching": len(filtered),
            "counts": {
                "CRITICAL": sum(1 for x in rows if x["risk_band"] == "CRITICAL"),
                "HIGH": sum(1 for x in rows if x["risk_band"] == "HIGH"),
                "WATCH": sum(1 for x in rows if x["risk_band"] == "WATCH"),
                "HEALTHY": sum(1 for x in rows if x["risk_band"] == "HEALTHY"),
                "IOT_NODES": sum(1 for x in rows if x["iot_node_id"]),
            },
            "items": filtered[:limit],
        }

    @classmethod
    async def get_dt_drawer(cls, db: AsyncSession, dt_id: uuid.UUID) -> dict[str, Any]:
        asset_sql = text(
            """
            SELECT
                dt.dt_id, dt.dt_code, dt.rated_kva, dt.install_date, dt.winding_type,
                dt.cooling_type, dt.lat, dt.lon, dt.location_label, dt.status,
                dt.iot_node_id, dt.consumers_connected, dt.replacement_cost_inr::float AS replacement_cost_inr,
                f.subdivision_code, f.feeder_code, f.feeder_name,
                rv.vendor_id, rv.name AS vendor_name, rv.repeat_failures_90d, rv.quality_score AS vendor_quality_score,
                rp.prediction_id, rp.prob_30d, rp.prob_60d, rp.prob_90d, rp.rul_days_p50,
                rp.risk_band, rp.subdivision_rank, rp.composite_priority_score,
                rp.shap_drivers, rp.feature_snapshot, rp.est_avoided_cost_inr::float AS est_avoided_cost_inr
            FROM distribution_transformers dt
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            LEFT JOIN repair_vendors rv ON rv.vendor_id = dt.last_repair_vendor_id
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            WHERE dt.dt_id = :dt_id
            """
        )
        asset = (await db.execute(asset_sql, {"dt_id": dt_id})).mappings().first()
        if not asset:
            raise HTTPException(status_code=404, detail="Distribution transformer not found")

        spark_sql = text(
            """
            SELECT
                time_bucket(INTERVAL '6 hours', ts) AS bucket,
                ROUND(AVG(load_pct)::numeric, 2)::float AS avg_load_pct,
                ROUND(MAX(load_pct)::numeric, 2)::float AS max_load_pct,
                ROUND(AVG(phase_unbalance_pct)::numeric, 2)::float AS avg_unbalance_pct,
                ROUND(MAX(oil_temp_c)::numeric, 2)::float AS max_oil_temp_c
            FROM dt_loading_telemetry
            WHERE dt_id = :dt_id AND ts >= now() - INTERVAL '30 days'
            GROUP BY bucket
            ORDER BY bucket ASC
            """
        )
        sparkline = [dict(r) for r in (await db.execute(spark_sql, {"dt_id": dt_id})).mappings().all()]

        logs_sql = text(
            """
            SELECT log_id, logged_at, source, raw_work_note, nlp_fault_tags, fault_categories,
                   severity_score, is_failure_event, is_resolved
            FROM maintenance_logs
            WHERE dt_id = :dt_id
            ORDER BY logged_at DESC
            LIMIT 15
            """
        )
        notes = [dict(r) for r in (await db.execute(logs_sql, {"dt_id": dt_id})).mappings().all()]

        wo = (
            await db.execute(
                select(DispatchWorkOrder).where(
                    DispatchWorkOrder.dt_id == dt_id,
                    DispatchWorkOrder.status.in_(["OPEN", "DISPATCHED", "IN_PROGRESS"]),
                )
            )
        ).scalar_one_or_none()

        all_cats: list[str] = []
        for n in notes:
            all_cats.extend(n["fault_categories"] or [])
        feat_snap = asset["feature_snapshot"] or {}
        checklist, spares = generate_smart_checklist(
            fault_categories=all_cats,
            shap_drivers=asset["shap_drivers"] or [],
            max_unbalance_pct=_max_unbalance_pct(feat_snap),
        )

        last_seen = await redis_manager.get_iot_last_seen(str(dt_id))
        iot_live, iot_label = cls._format_iot_status(asset["iot_node_id"], last_seen, time.time())

        return {
            "asset": dict(asset),
            "iot_live": iot_live,
            "iot_status_label": iot_label,
            "sparkline_30d": sparkline,
            "work_notes_timeline": notes,
            "auto_checklist": checklist,
            "recommended_spares": spares,
            "active_work_order": {
                "order_id": wo.order_id,
                "status": wo.status,
                "assigned_crew_id": wo.assigned_crew_id,
                "checklist_items": wo.checklist_items,
                "recommended_spares": wo.recommended_spares,
                "dispatched_at": wo.dispatched_at,
                "version": wo.version,
            }
            if wo
            else None,
        }

    @classmethod
    async def get_localized_crew_brief(
        cls, db: AsyncSession, dt_id: uuid.UUID, lang: str = "en"
    ) -> dict[str, Any]:
        drawer = await cls.get_dt_drawer(db, dt_id)
        asset = drawer["asset"]
        bullets = []
        for step in drawer["auto_checklist"][:3]:
            cat = step["category"]
            if lang == "hi":
                bullets.append(step["instruction_hi"])
            elif lang == "or":
                bullets.append(ODIA_PLAYBOOK_PREFIX.get(cat, step["instruction_en"]))
            else:
                bullets.append(step["instruction_en"])
        return {
            "dt_id": str(dt_id),
            "dt_code": asset["dt_code"],
            "language": lang,
            "risk_band": asset["risk_band"],
            "prob_30d": asset["prob_30d"],
            "top_drivers": [d["label"] for d in (asset["shap_drivers"] or [])[:3]],
            "bullets": bullets,
            "recommended_spares": drawer["recommended_spares"],
        }

    @classmethod
    async def dispatch_crew(cls, db: AsyncSession, req: DispatchCreateRequest) -> dict[str, Any]:
        dt_row = (
            await db.execute(
                select(DistributionTransformer)
                .where(DistributionTransformer.dt_id == req.dt_id)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if dt_row is None:
            raise HTTPException(status_code=404, detail="Distribution transformer not found")

        crew = (
            await db.execute(
                select(Crew).where(Crew.crew_id == req.assigned_crew_id).with_for_update()
            )
        ).scalar_one_or_none()
        if crew is None:
            raise HTTPException(status_code=404, detail="Crew not found")

        pred = (
            await db.execute(
                select(RiskPrediction).where(
                    RiskPrediction.dt_id == req.dt_id, RiskPrediction.is_latest.is_(True)
                )
            )
        ).scalar_one_or_none()

        logs = (
            await db.execute(
                select(MaintenanceLog)
                .where(MaintenanceLog.dt_id == req.dt_id)
                .order_by(MaintenanceLog.logged_at.desc())
                .limit(10)
            )
        ).scalars().all()
        cats: list[str] = []
        for lg in logs:
            cats.extend(lg.fault_categories or [])

        checklist, spares = generate_smart_checklist(
            fault_categories=cats,
            shap_drivers=pred.shap_drivers if pred else [],
            max_unbalance_pct=_max_unbalance_pct(pred.feature_snapshot if pred else None),
        )
        if req.custom_checklist:
            checklist = req.custom_checklist

        dt_code = dt_row.dt_code
        dt_lat, dt_lon = dt_row.lat, dt_row.lon
        now_ts = datetime.now(UTC)
        wo = DispatchWorkOrder(
            dt_id=req.dt_id,
            prediction_id=pred.prediction_id if pred else None,
            assigned_crew_id=req.assigned_crew_id,
            priority_rank=pred.subdivision_rank if (pred and pred.subdivision_rank) else 1,
            status="DISPATCHED",
            checklist_items=checklist,
            recommended_spares=spares,
            dispatched_by=req.dispatched_by,
            dispatched_at=now_ts,
        )
        db.add(wo)
        try:
            await db.flush()
        except IntegrityError:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Transformer {dt_code} already has an active work order locked to a crew.",
            )

        gmaps_url = f"https://maps.google.com/?q={dt_lat},{dt_lon}"
        pwa_link = f"/field/orders/{wo.order_id}"
        risk_pct = round((pred.prob_30d * 100.0) if pred else 85.0, 1)
        spares_txt = ", ".join(spares[:3]) if spares else "Standard PPE & Clamp Meter"
        msg_text = (
            f"[PHASOR DISPATCH] {dt_code} ({dt_row.rated_kva} kVA) | Risk {risk_pct}% | "
            f"Carry: {spares_txt} | Map: {gmaps_url} | Checklist: {pwa_link}"
        )
        wa_digits = "".join(ch for ch in crew.phone if ch.isdigit())
        wa_url = f"https://wa.me/{wa_digits}?text={urllib.parse.quote(msg_text)}"
        tg_url = f"https://t.me/share/url?url={urllib.parse.quote(gmaps_url)}&text={urllib.parse.quote(msg_text)}"

        notifs = [
            DispatchNotification(
                order_id=wo.order_id,
                crew_id=crew.crew_id,
                channel="WHATSAPP",
                recipient=crew.whatsapp_number or crew.phone,
                deep_link_url=wa_url,
                gmaps_url=gmaps_url,
                message_text=msg_text,
            ),
            DispatchNotification(
                order_id=wo.order_id,
                crew_id=crew.crew_id,
                channel="TELEGRAM",
                recipient=crew.telegram_chat_id or crew.crew_code,
                deep_link_url=tg_url,
                gmaps_url=gmaps_url,
                message_text=msg_text,
            ),
        ]
        db.add_all(notifs)

        crew.active_order_count += 1
        dt_row.status = "MAINTENANCE"
        dt_row.version += 1
        await AuditService.record(
            db,
            actor=req.dispatched_by,
            action="DISPATCH_CREW",
            entity_type="work_order",
            entity_id=str(wo.order_id),
            details={"dt_code": dt_code, "crew_code": crew.crew_code, "priority_rank": wo.priority_rank},
        )
        await db.commit()
        await db.refresh(wo)

        await redis_manager.invalidate_subdivision_queue(crew.subdivision_code)

        return {
            "order_id": wo.order_id,
            "dt_id": wo.dt_id,
            "dt_code": dt_code,
            "assigned_crew_id": wo.assigned_crew_id,
            "priority_rank": wo.priority_rank,
            "status": wo.status,
            "checklist_items": wo.checklist_items,
            "recommended_spares": wo.recommended_spares,
            "field_outcome": wo.field_outcome,
            "lineman_notes": wo.lineman_notes,
            "dispatched_at": wo.dispatched_at,
            "closed_at": wo.closed_at,
            "version": wo.version,
            "notifications": [
                {
                    "channel": n.channel,
                    "recipient": n.recipient,
                    "deep_link_url": n.deep_link_url,
                    "gmaps_url": n.gmaps_url,
                    "message_text": n.message_text,
                }
                for n in notifs
            ],
        }

    @staticmethod
    async def list_work_orders(
        db: AsyncSession,
        subdivision_code: str | None = None,
        status_filter: str | None = None,
        crew_id: uuid.UUID | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                wo.order_id, wo.dt_id, dt.dt_code, dt.rated_kva, dt.lat, dt.lon, dt.location_label,
                f.subdivision_code, f.feeder_code,
                wo.assigned_crew_id, c.crew_code, c.lead_name AS crew_lead_name,
                wo.priority_rank, wo.status, wo.checklist_items, wo.recommended_spares,
                wo.field_outcome, wo.lineman_notes, wo.photo_urls,
                wo.dispatched_by, wo.dispatched_at, wo.closed_at, wo.avoided_cost_verified_inr::float AS avoided_cost_verified_inr,
                wo.version
            FROM dispatch_work_orders wo
            JOIN distribution_transformers dt ON dt.dt_id = wo.dt_id
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            LEFT JOIN crews c ON c.crew_id = wo.assigned_crew_id
            WHERE (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
              AND (CAST(:st AS text) IS NULL OR wo.status = CAST(:st AS text))
              AND (CAST(:cid AS uuid) IS NULL OR wo.assigned_crew_id = CAST(:cid AS uuid))
            ORDER BY wo.created_at DESC
            LIMIT :lim
            """
        )
        rows = (
            await db.execute(
                sql, {"subdiv": subdivision_code, "st": status_filter, "cid": crew_id, "lim": limit}
            )
        ).mappings().all()
        return [dict(r) for r in rows]

    @staticmethod
    async def get_work_order_detail(db: AsyncSession, order_id: uuid.UUID) -> dict[str, Any]:
        sql = text(
            """
            SELECT
                wo.*, dt.dt_code, dt.rated_kva, dt.lat, dt.lon, dt.location_label,
                f.subdivision_code, f.feeder_code, c.crew_code, c.lead_name AS crew_lead_name
            FROM dispatch_work_orders wo
            JOIN distribution_transformers dt ON dt.dt_id = wo.dt_id
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            LEFT JOIN crews c ON c.crew_id = wo.assigned_crew_id
            WHERE wo.order_id = :oid
            """
        )
        row = (await db.execute(sql, {"oid": order_id})).mappings().first()
        if not row:
            raise HTTPException(status_code=404, detail="Work order not found")

        notifs = (
            await db.execute(select(DispatchNotification).where(DispatchNotification.order_id == order_id))
        ).scalars().all()
        photos = (
            await db.execute(select(WorkOrderPhoto).where(WorkOrderPhoto.order_id == order_id))
        ).scalars().all()

        out = dict(row)
        out["notifications"] = [
            {"channel": n.channel, "recipient": n.recipient, "deep_link_url": n.deep_link_url, "gmaps_url": n.gmaps_url}
            for n in notifs
        ]
        out["photos"] = [
            {"photo_id": p.photo_id, "filename": p.filename, "url": f"/api/v1/dispatch/field/photos/{p.photo_id}", "caption": p.caption}
            for p in photos
        ]
        return out

    @staticmethod
    async def cancel_work_order(
        db: AsyncSession, order_id: uuid.UUID, reason: str, actor: str
    ) -> dict[str, Any]:
        wo = (
            await db.execute(
                select(DispatchWorkOrder).where(DispatchWorkOrder.order_id == order_id).with_for_update()
            )
        ).scalar_one_or_none()
        if wo is None:
            raise HTTPException(status_code=404, detail="Work order not found")
        try:
            WorkOrderFSM.validate_transition(wo.status, "CANCELLED")
        except InvalidStateTransitionError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        now_ts = datetime.now(UTC)
        wo.status = "CANCELLED"
        wo.lineman_notes = reason
        wo.closed_at = now_ts
        wo.version += 1

        dt_row = (
            await db.execute(select(DistributionTransformer).where(DistributionTransformer.dt_id == wo.dt_id))
        ).scalar_one()
        dt_row.status = "ACTIVE"

        if wo.assigned_crew_id:
            crew = (await db.execute(select(Crew).where(Crew.crew_id == wo.assigned_crew_id))).scalar_one_or_none()
            if crew and crew.active_order_count > 0:
                crew.active_order_count -= 1

        await AuditService.record(
            db,
            actor=actor,
            action="CANCEL_WORK_ORDER",
            entity_type="work_order",
            entity_id=str(order_id),
            details={"reason": reason},
        )
        await db.commit()
        await redis_manager.invalidate_subdivision_queue()
        return {"order_id": wo.order_id, "status": wo.status, "version": wo.version}

    @classmethod
    async def get_crew_pwa_assignments(cls, db: AsyncSession, crew_id: uuid.UUID) -> dict[str, Any]:
        crew = (await db.execute(select(Crew).where(Crew.crew_id == crew_id))).scalar_one_or_none()
        if crew is None:
            raise HTTPException(status_code=404, detail="Crew not found")
        orders = await cls.list_work_orders(db, crew_id=crew_id, limit=25)
        active = [o for o in orders if o["status"] in {"OPEN", "DISPATCHED", "IN_PROGRESS"}]
        for o in active:
            o["gmaps_url"] = f"https://maps.google.com/?q={o['lat']},{o['lon']}"
        return {
            "crew": {
                "crew_id": crew.crew_id,
                "crew_code": crew.crew_code,
                "lead_name": crew.lead_name,
                "preferred_lang": crew.preferred_lang,
            },
            "synced_at": datetime.now(UTC),
            "assignments": active,
        }

    @classmethod
    async def sync_field_work_order(
        cls,
        db: AsyncSession,
        req: FieldSyncRequest,
        idempotency_key: str | None,
    ) -> tuple[int, dict[str, Any]]:
        payload_dict = req.model_dump(mode="json")
        if idempotency_key:
            cached = await IdempotencyService.check_existing(
                db, idempotency_key, "/api/v1/dispatch/field/sync", payload_dict
            )
            if cached is not None:
                return cached

        wo = (
            await db.execute(
                select(DispatchWorkOrder)
                .where(DispatchWorkOrder.order_id == req.order_id)
                .with_for_update()
            )
        ).scalar_one_or_none()
        if wo is None:
            raise HTTPException(status_code=404, detail="Work order not found")

        if req.expected_version is not None and wo.version != req.expected_version:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Version mismatch: server={wo.version}, client={req.expected_version}",
            )

        try:
            WorkOrderFSM.validate_transition(
                wo.status,
                req.target_status,
                assigned_crew_id=wo.assigned_crew_id,
                field_outcome=req.field_outcome,
            )
        except InvalidStateTransitionError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

        now_ts = datetime.now(UTC)
        dt_row = (
            await db.execute(
                select(DistributionTransformer).where(DistributionTransformer.dt_id == wo.dt_id)
            )
        ).scalar_one()

        wo.status = req.target_status
        if req.checklist_items is not None:
            wo.checklist_items = req.checklist_items
        if req.lineman_notes is not None:
            wo.lineman_notes = req.lineman_notes
        if req.lineman_voice_lang is not None:
            wo.lineman_voice_lang = req.lineman_voice_lang
        if req.photo_urls:
            wo.photo_urls = list(dict.fromkeys([*(wo.photo_urls or []), *req.photo_urls]))
        if req.target_status == "IN_PROGRESS" and wo.started_at is None:
            wo.started_at = now_ts

        is_closing = req.target_status in {"VERIFIED_CLOSED", "FALSE_ALARM_CLOSED"}
        if is_closing:
            wo.field_outcome = req.field_outcome
            wo.closed_at = now_ts
            dt_row.status = "ACTIVE"
            if wo.assigned_crew_id:
                crew = (
                    await db.execute(select(Crew).where(Crew.crew_id == wo.assigned_crew_id))
                ).scalar_one_or_none()
                if crew and crew.active_order_count > 0:
                    crew.active_order_count -= 1

            if req.field_outcome in {"FAULT_FOUND", "PREVENTED"}:
                wo.avoided_cost_verified_inr = float(dt_row.replacement_cost_inr) * 0.85
            else:
                wo.avoided_cost_verified_inr = 0.0

            feedback_text = req.lineman_notes or f"Field outcome verified: {req.field_outcome}"
            parsed = nlp_service.parse(feedback_text)
            db.add(
                MaintenanceLog(
                    dt_id=wo.dt_id,
                    logged_at=now_ts,
                    source="FIELD_PWA",
                    raw_work_note=feedback_text,
                    normalized_note=parsed["normalized_note"],
                    nlp_fault_tags=parsed["nlp_fault_tags"],
                    fault_categories=parsed["fault_categories"],
                    severity_score=parsed["severity_score"],
                    embedding_pca8=parsed["embedding_pca8"],
                    repair_vendor_id=dt_row.last_repair_vendor_id,
                    is_failure_event=(req.field_outcome == "FAULT_FOUND"),
                    is_resolved=True,
                    resolved_at=now_ts,
                    note_hash=parsed["note_hash"],
                )
            )
            if req.field_outcome in {"FAULT_FOUND", "PREVENTED"}:
                await db.execute(
                    text(
                        "UPDATE maintenance_logs SET is_resolved = TRUE, resolved_at = :now_ts "
                        "WHERE dt_id = :dt_id AND is_resolved = FALSE"
                    ),
                    {"dt_id": wo.dt_id, "now_ts": now_ts},
                )

        wo.version += 1
        wo.updated_at = now_ts

        response_body = {
            "order_id": str(wo.order_id),
            "dt_id": str(wo.dt_id),
            "dt_code": dt_row.dt_code,
            "assigned_crew_id": str(wo.assigned_crew_id) if wo.assigned_crew_id else None,
            "priority_rank": wo.priority_rank,
            "status": wo.status,
            "checklist_items": wo.checklist_items,
            "recommended_spares": wo.recommended_spares,
            "field_outcome": wo.field_outcome,
            "lineman_notes": wo.lineman_notes,
            "dispatched_at": wo.dispatched_at.isoformat() if wo.dispatched_at else None,
            "closed_at": wo.closed_at.isoformat() if wo.closed_at else None,
            "version": wo.version,
        }

        if idempotency_key:
            await IdempotencyService.save_record(
                db,
                idempotency_key=idempotency_key,
                endpoint="/api/v1/dispatch/field/sync",
                payload=payload_dict,
                response_status=200,
                response_body=response_body,
            )

        await AuditService.record(
            db,
            actor="FIELD_LINEMAN",
            action=f"FIELD_SYNC_{req.target_status}",
            entity_type="work_order",
            entity_id=str(wo.order_id),
            details={"field_outcome": req.field_outcome, "version": wo.version},
        )
        await db.commit()
        await redis_manager.invalidate_subdivision_queue()

        if is_closing:
            await event_bus.publish(
                DomainEvent(
                    event_type="FEEDBACK_RETRAIN",
                    payload={"order_id": str(wo.order_id), "dt_id": str(wo.dt_id), "outcome": req.field_outcome},
                ),
                enqueue_async=True,
            )

        return 200, response_body

    @classmethod
    async def sync_field_batch(cls, db: AsyncSession, body: BatchFieldSyncRequest) -> dict[str, Any]:
        results = []
        for item in body.items:
            try:
                code, resp = await cls.sync_field_work_order(db, item.payload, item.client_mutation_id)
                results.append({"client_mutation_id": item.client_mutation_id, "status_code": code, "result": resp})
            except HTTPException as exc:
                results.append(
                    {"client_mutation_id": item.client_mutation_id, "status_code": exc.status_code, "error": exc.detail}
                )
        return {"processed": len(results), "results": results}

    @staticmethod
    async def upload_work_order_photo(
        db: AsyncSession,
        order_id: uuid.UUID,
        file: UploadFile,
        caption: str | None = None,
    ) -> dict[str, Any]:
        wo = (
            await db.execute(select(DispatchWorkOrder).where(DispatchWorkOrder.order_id == order_id))
        ).scalar_one_or_none()
        if wo is None:
            raise HTTPException(status_code=404, detail="Work order not found")

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty photo file")

        photo_id = uuid.uuid4()
        upload_dir = Path(settings.UPLOAD_PHOTO_DIR)
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename or "inspection.jpg").name
        storage_path = upload_dir / f"{photo_id}_{safe_name}"
        storage_path.write_bytes(raw)

        photo_url = f"/api/v1/dispatch/field/photos/{photo_id}"
        rec = WorkOrderPhoto(
            photo_id=photo_id,
            order_id=order_id,
            filename=safe_name,
            content_type=file.content_type or "image/jpeg",
            file_size_bytes=len(raw),
            storage_path=str(storage_path),
            caption=caption,
        )
        db.add(rec)
        wo.photo_urls = [*(wo.photo_urls or []), photo_url]
        await db.commit()
        return {
            "photo_id": photo_id,
            "order_id": order_id,
            "url": photo_url,
            "filename": safe_name,
            "file_size_bytes": len(raw),
        }

    @staticmethod
    async def get_photo_response(db: AsyncSession, photo_id: uuid.UUID) -> FileResponse:
        rec = (
            await db.execute(select(WorkOrderPhoto).where(WorkOrderPhoto.photo_id == photo_id))
        ).scalar_one_or_none()
        if rec is None or not Path(rec.storage_path).exists():
            raise HTTPException(status_code=404, detail="Photo not found")
        return FileResponse(path=rec.storage_path, media_type=rec.content_type, filename=rec.filename)

    @staticmethod
    async def optimize_crew_route(
        db: AsyncSession,
        subdivision_code: str,
        top_k: int = 5,
        crew_lat: float | None = None,
        crew_lon: float | None = None,
    ) -> dict[str, Any]:
        subdiv = (
            await db.execute(select(Subdivision).where(Subdivision.subdivision_code == subdivision_code))
        ).scalar_one_or_none()
        if subdiv is None:
            raise HTTPException(status_code=404, detail="Subdivision not found")

        origin_lat = crew_lat if crew_lat is not None else (subdiv.depot_lat or 20.305)
        origin_lon = crew_lon if crew_lon is not None else (subdiv.depot_lon or 85.831)
        origin = Waypoint(
            node_id="DEPOT",
            label=f"{subdiv.name} Depot",
            lat=origin_lat,
            lon=origin_lon,
            prob_30d=0.0,
            risk_band="DEPOT",
        )

        sql = text(
            """
            SELECT dt.dt_id::text AS dt_id, dt.dt_code, dt.lat, dt.lon, rp.prob_30d, rp.risk_band
            FROM distribution_transformers dt
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            WHERE f.subdivision_code = :subdiv AND dt.status != 'DECOMMISSIONED'
            ORDER BY rp.composite_priority_score DESC
            LIMIT :top_k
            """
        )
        rows = (await db.execute(sql, {"subdiv": subdivision_code, "top_k": top_k})).mappings().all()
        stops = [
            Waypoint(
                node_id=r["dt_id"],
                label=r["dt_code"],
                lat=float(r["lat"]),
                lon=float(r["lon"]),
                prob_30d=float(r["prob_30d"]),
                risk_band=r["risk_band"],
            )
            for r in rows
        ]
        route = CrewRouteOptimizer.optimize(origin, stops)
        return {
            "subdivision_code": subdivision_code,
            "total_distance_km": route.total_distance_km,
            "naive_distance_km": route.naive_distance_km,
            "distance_saved_km": route.distance_saved_km,
            "est_total_travel_minutes": route.est_total_travel_minutes,
            "ordered_waypoints": [
                {
                    "node_id": w.node_id,
                    "label": w.label,
                    "lat": w.lat,
                    "lon": w.lon,
                    "prob_30d": w.prob_30d,
                    "risk_band": w.risk_band,
                }
                for w in route.ordered_waypoints
            ],
            "legs": [
                {
                    "from_id": leg.from_id,
                    "to_id": leg.to_id,
                    "distance_km": leg.distance_km,
                    "est_minutes": leg.est_minutes,
                }
                for leg in route.legs
            ],
        }

    @staticmethod
    async def get_executive_roi(db: AsyncSession) -> dict[str, Any]:
        summary_sql = text(
            """
            SELECT
                COUNT(DISTINCT dt.dt_id) AS total_dts,
                COUNT(DISTINCT dt.dt_id) FILTER (WHERE rp.risk_band = 'CRITICAL') AS critical_dts,
                COUNT(DISTINCT dt.dt_id) FILTER (WHERE rp.risk_band = 'HIGH') AS high_dts,
                COALESCE(SUM(rp.est_avoided_cost_inr) FILTER (WHERE rp.risk_band IN ('CRITICAL', 'HIGH')), 0)::float AS at_risk_exposure_inr,
                (SELECT COUNT(*) FROM dispatch_work_orders WHERE status = 'VERIFIED_CLOSED' AND field_outcome IN ('FAULT_FOUND', 'PREVENTED')) AS burnouts_prevented,
                (SELECT COALESCE(SUM(avoided_cost_verified_inr), 0)::float FROM dispatch_work_orders WHERE status = 'VERIFIED_CLOSED') AS verified_avoided_spend_inr,
                (SELECT COUNT(*) FROM dispatch_work_orders WHERE status = 'FALSE_ALARM_CLOSED') AS false_alarms
            FROM distribution_transformers dt
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            """
        )
        summary = dict((await db.execute(summary_sql)).mappings().first() or {})

        vendors_sql = text(
            """
            SELECT vendor_id, vendor_code, name, total_repairs, repeat_failures_90d, quality_score
            FROM repair_vendors
            ORDER BY repeat_failures_90d DESC, quality_score ASC
            """
        )
        vendors = [dict(r) for r in (await db.execute(vendors_sql)).mappings().all()]

        bench_sql = text(
            """
            SELECT model_version, recall_at_top_10_pct, baseline_age_recall_at_10_pct, lift_at_10_pct, roc_auc_30d, concordance_index, trained_at
            FROM model_registry_runs
            ORDER BY trained_at DESC
            LIMIT 1
            """
        )
        bench = (await db.execute(bench_sql)).mappings().first()

        return {
            "summary": summary,
            "vendor_audit": vendors,
            "latest_model_benchmark": dict(bench) if bench else None,
        }

    @staticmethod
    async def get_subdivision_heatmap(db: AsyncSession) -> list[dict[str, Any]]:
        """Division / Ops Head sub-division comparison heatmap (Persona 3)."""
        sql = text(
            """
            SELECT
                s.subdivision_code,
                s.name AS subdivision_name,
                s.division_name,
                s.circle_zone,
                COUNT(DISTINCT dt.dt_id) AS total_dts,
                COUNT(DISTINCT dt.dt_id) FILTER (WHERE rp.risk_band = 'CRITICAL') AS critical_dts,
                COUNT(DISTINCT dt.dt_id) FILTER (WHERE rp.risk_band = 'HIGH') AS high_dts,
                ROUND(COALESCE(AVG(rp.prob_30d) * 100.0, 0)::numeric, 1)::float AS avg_risk_pct,
                COALESCE(SUM(rp.est_avoided_cost_inr) FILTER (WHERE rp.risk_band IN ('CRITICAL', 'HIGH')), 0)::float AS exposure_inr,
                COUNT(DISTINCT wo.order_id) FILTER (WHERE wo.status = 'VERIFIED_CLOSED' AND wo.field_outcome IN ('FAULT_FOUND', 'PREVENTED')) AS burnouts_prevented,
                COALESCE(SUM(wo.avoided_cost_verified_inr) FILTER (WHERE wo.status = 'VERIFIED_CLOSED'), 0)::float AS avoided_spend_inr
            FROM subdivisions s
            LEFT JOIN feeders f ON f.subdivision_code = s.subdivision_code
            LEFT JOIN distribution_transformers dt ON dt.feeder_id = f.feeder_id
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            LEFT JOIN dispatch_work_orders wo ON wo.dt_id = dt.dt_id
            GROUP BY s.subdivision_code
            ORDER BY critical_dts DESC, avg_risk_pct DESC
            """
        )
        rows = (await db.execute(sql)).mappings().all()
        return [dict(r) for r in rows]
