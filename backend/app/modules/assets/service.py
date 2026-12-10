import json
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import (
    Crew,
    DistributionTransformer,
    Feeder,
    MaintenanceLog,
    Subdivision,
)
from app.db.redis_client import redis_manager
from app.modules.assets.schemas import AddEngineerNoteRequest, TransformerCreate
from app.modules.auth.service import AuditService
from app.modules.nlp.service import nlp_service

settings = get_settings()


class AssetsService:
    @staticmethod
    async def list_subdivisions(db: AsyncSession) -> list[dict[str, Any]]:
        rows = (await db.execute(select(Subdivision).order_by(Subdivision.subdivision_code))).scalars().all()
        return [
            {
                "subdivision_code": s.subdivision_code,
                "name": s.name,
                "division_name": s.division_name,
                "circle_zone": s.circle_zone,
                "state_discom": s.state_discom,
                "depot_lat": s.depot_lat,
                "depot_lon": s.depot_lon,
            }
            for s in rows
        ]

    @staticmethod
    async def list_feeders(db: AsyncSession, subdivision_code: str | None = None) -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                f.feeder_id, f.subdivision_code, f.feeder_code, f.feeder_name,
                f.voltage_kv::float AS voltage_kv, f.circle_zone, f.substation_name,
                COUNT(dt.dt_id) AS dt_count,
                COUNT(rp.prediction_id) FILTER (WHERE rp.risk_band = 'CRITICAL') AS critical_count
            FROM feeders f
            LEFT JOIN distribution_transformers dt ON dt.feeder_id = f.feeder_id
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            WHERE (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
            GROUP BY f.feeder_id
            ORDER BY critical_count DESC, f.feeder_code ASC
            """
        )
        rows = (await db.execute(sql, {"subdiv": subdivision_code})).mappings().all()
        return [dict(r) for r in rows]

    @staticmethod
    async def get_feeders_geojson(db: AsyncSession, subdivision_code: str | None = None) -> dict[str, Any]:
        """Returns RFC-7946 GeoJSON FeatureCollection of 11 kV feeder lines for Leaflet."""
        sql = text(
            """
            SELECT
                f.feeder_id::text AS feeder_id,
                f.subdivision_code,
                f.feeder_code,
                f.feeder_name,
                f.voltage_kv::float AS voltage_kv,
                ST_AsGeoJSON(f.route_geom::geometry) AS geom_json,
                COUNT(dt.dt_id) AS dt_count,
                COUNT(rp.prediction_id) FILTER (WHERE rp.risk_band = 'CRITICAL') AS critical_count
            FROM feeders f
            LEFT JOIN distribution_transformers dt ON dt.feeder_id = f.feeder_id
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            WHERE (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
              AND f.route_geom IS NOT NULL
            GROUP BY f.feeder_id
            ORDER BY f.feeder_code
            """
        )
        rows = (await db.execute(sql, {"subdiv": subdivision_code})).mappings().all()
        features = []
        for r in rows:
            features.append(
                {
                    "type": "Feature",
                    "geometry": json.loads(r["geom_json"]),
                    "properties": {
                        "feeder_id": r["feeder_id"],
                        "subdivision_code": r["subdivision_code"],
                        "feeder_code": r["feeder_code"],
                        "feeder_name": r["feeder_name"],
                        "voltage_kv": r["voltage_kv"],
                        "dt_count": r["dt_count"],
                        "critical_count": r["critical_count"],
                    },
                }
            )
        return {"type": "FeatureCollection", "features": features}

    @staticmethod
    async def list_crews(db: AsyncSession, subdivision_code: str | None = None) -> list[dict[str, Any]]:
        stmt = select(Crew)
        if subdivision_code:
            stmt = stmt.where(Crew.subdivision_code == subdivision_code)
        stmt = stmt.order_by(Crew.is_available.desc(), Crew.active_order_count.asc(), Crew.crew_code.asc())
        rows = (await db.execute(stmt)).scalars().all()
        return [
            {
                "crew_id": c.crew_id,
                "subdivision_code": c.subdivision_code,
                "crew_code": c.crew_code,
                "lead_name": c.lead_name,
                "phone": c.phone,
                "active_order_count": c.active_order_count,
                "is_available": c.is_available,
                "preferred_lang": c.preferred_lang,
                "current_lat": c.current_lat,
                "current_lon": c.current_lon,
            }
            for c in rows
        ]

    @staticmethod
    async def create_transformer(db: AsyncSession, body: TransformerCreate) -> dict[str, Any]:
        feeder = (
            await db.execute(select(Feeder).where(Feeder.feeder_code == body.feeder_code))
        ).scalar_one_or_none()
        if feeder is None:
            raise HTTPException(status_code=404, detail=f"Feeder '{body.feeder_code}' not found")

        dt_id = uuid.uuid4()
        try:
            await db.execute(
                text(
                    """
                    INSERT INTO distribution_transformers
                        (dt_id, dt_code, feeder_id, rated_kva, install_date, winding_type,
                         lat, lon, geo_point, iot_node_id, replacement_cost_inr,
                         criticality_weight, consumers_connected, location_label)
                    VALUES
                        (:dt_id, :dt_code, :fid, :kva, :inst_date, :winding,
                         :lat, :lon, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography,
                         :iot_node_id, :rep_cost, :crit_w, :cons, :label)
                    """
                ),
                {
                    "dt_id": dt_id,
                    "dt_code": body.dt_code,
                    "fid": feeder.feeder_id,
                    "kva": body.rated_kva,
                    "inst_date": body.install_date,
                    "winding": body.winding_type,
                    "lat": body.lat,
                    "lon": body.lon,
                    "iot_node_id": body.iot_node_id,
                    "rep_cost": body.replacement_cost_inr,
                    "crit_w": body.criticality_weight,
                    "cons": body.consumers_connected,
                    "label": body.location_label,
                },
            )
            await AuditService.record(
                db,
                actor="DATA_ADMIN",
                action="CREATE_TRANSFORMER",
                entity_type="distribution_transformer",
                entity_id=str(dt_id),
                details={"dt_code": body.dt_code, "feeder_code": body.feeder_code},
            )
            await db.commit()
        except IntegrityError as exc:
            await db.rollback()
            raise HTTPException(status_code=409, detail=f"Duplicate dt_code or iot_node_id: {exc.orig}")
        return {"dt_id": dt_id, "dt_code": body.dt_code, "feeder_code": body.feeder_code, "status": "ACTIVE"}

    @staticmethod
    async def pair_iot_node(db: AsyncSession, dt_id: uuid.UUID, iot_node_id: str | None) -> dict[str, Any]:
        dt = (
            await db.execute(select(DistributionTransformer).where(DistributionTransformer.dt_id == dt_id))
        ).scalar_one_or_none()
        if dt is None:
            raise HTTPException(status_code=404, detail="Distribution transformer not found")
        dt.iot_node_id = iot_node_id
        dt.updated_at = datetime.now(UTC)
        try:
            await AuditService.record(
                db,
                actor="SUBDIV_ENGINEER",
                action="PAIR_IOT_NODE",
                entity_type="distribution_transformer",
                entity_id=str(dt_id),
                details={"dt_code": dt.dt_code, "iot_node_id": iot_node_id},
            )
            await db.commit()
        except IntegrityError:
            await db.rollback()
            raise HTTPException(status_code=409, detail=f"iot_node_id '{iot_node_id}' is already paired")
        await redis_manager.invalidate_subdivision_queue()
        return {"dt_id": dt.dt_id, "dt_code": dt.dt_code, "iot_node_id": dt.iot_node_id}

    @staticmethod
    async def add_engineer_note(
        db: AsyncSession, dt_id: uuid.UUID, body: AddEngineerNoteRequest
    ) -> dict[str, Any]:
        dt = (
            await db.execute(select(DistributionTransformer).where(DistributionTransformer.dt_id == dt_id))
        ).scalar_one_or_none()
        if dt is None:
            raise HTTPException(status_code=404, detail="Distribution transformer not found")

        parsed = nlp_service.parse(body.raw_work_note)
        now_ts = datetime.now(UTC)
        log = MaintenanceLog(
            dt_id=dt_id,
            logged_at=now_ts,
            source="ENGINEER_NOTE",
            raw_work_note=body.raw_work_note,
            normalized_note=parsed["normalized_note"],
            nlp_fault_tags=parsed["nlp_fault_tags"],
            fault_categories=parsed["fault_categories"],
            severity_score=parsed["severity_score"],
            embedding_pca8=parsed["embedding_pca8"],
            repair_vendor_id=dt.last_repair_vendor_id,
            is_failure_event=body.is_failure_event,
            is_resolved=False,
            note_hash=parsed["note_hash"],
        )
        db.add(log)
        await db.commit()
        await db.refresh(log)
        await redis_manager.invalidate_subdivision_queue()
        return {
            "log_id": log.log_id,
            "dt_id": log.dt_id,
            "logged_at": log.logged_at,
            "fault_categories": log.fault_categories,
            "nlp_fault_tags": log.nlp_fault_tags,
            "severity_score": log.severity_score,
        }

    @staticmethod
    async def resolve_note(db: AsyncSession, log_id: uuid.UUID) -> dict[str, Any]:
        log = (
            await db.execute(select(MaintenanceLog).where(MaintenanceLog.log_id == log_id))
        ).scalar_one_or_none()
        if log is None:
            raise HTTPException(status_code=404, detail="Maintenance log not found")
        log.is_resolved = True
        log.resolved_at = datetime.now(UTC)
        await db.commit()
        return {"log_id": log.log_id, "is_resolved": True, "resolved_at": log.resolved_at}

    @staticmethod
    async def get_gis_map_features(
        db: AsyncSession,
        subdivision_code: str | None = None,
        feeder_code: str | None = None,
        risk_band: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                dt.dt_id, dt.dt_code, f.feeder_code, f.feeder_name,
                dt.rated_kva, dt.winding_type, dt.lat, dt.lon, dt.location_label,
                dt.status, dt.iot_node_id, dt.iot_last_seen_at,
                rp.prob_30d, rp.risk_band, rp.subdivision_rank,
                (
                    SELECT ml.fault_categories[1]
                    FROM maintenance_logs ml
                    WHERE ml.dt_id = dt.dt_id AND array_length(ml.fault_categories, 1) > 0
                    ORDER BY ml.logged_at DESC
                    LIMIT 1
                ) AS top_fault_tag,
                wo.status AS active_order_status
            FROM distribution_transformers dt
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            LEFT JOIN dispatch_work_orders wo ON wo.dt_id = dt.dt_id
                AND wo.status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS')
            WHERE (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
              AND (CAST(:feeder AS text) IS NULL OR f.feeder_code = CAST(:feeder AS text))
              AND (CAST(:band AS text) IS NULL OR rp.risk_band = CAST(:band AS text))
            ORDER BY rp.subdivision_rank ASC NULLS LAST, dt.dt_code ASC
            """
        )
        rows = (
            await db.execute(
                sql,
                {"subdiv": subdivision_code, "feeder": feeder_code, "band": risk_band},
            )
        ).mappings().all()

        now_epoch = time.time()
        out = []
        for r in rows:
            item = dict(r)
            iot_live = False
            if item["iot_node_id"]:
                last_seen = await redis_manager.get_iot_last_seen(str(item["dt_id"]))
                if last_seen and (now_epoch - last_seen) <= settings.IOT_OFFLINE_THRESHOLD_SECONDS:
                    iot_live = True
            item["iot_live"] = iot_live
            item.pop("iot_last_seen_at", None)
            out.append(item)
        return out

    @staticmethod
    async def find_nearby_dts(
        db: AsyncSession,
        lat: float,
        lon: float,
        radius_km: float = 5.0,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                dt.dt_id, dt.dt_code, dt.lat, dt.lon,
                ROUND((ST_Distance(dt.geo_point, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography) / 1000.0)::numeric, 3)::float AS distance_km,
                rp.risk_band, rp.prob_30d
            FROM distribution_transformers dt
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            WHERE ST_DWithin(
                dt.geo_point,
                ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography,
                :radius_m
            )
            ORDER BY distance_km ASC
            LIMIT :lim
            """
        )
        rows = (
            await db.execute(
                sql, {"lat": lat, "lon": lon, "radius_m": radius_km * 1000.0, "lim": limit}
            )
        ).mappings().all()
        return [dict(r) for r in rows]
