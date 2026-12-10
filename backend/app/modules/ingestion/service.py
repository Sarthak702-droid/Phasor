import csv
from datetime import UTC, datetime
import hashlib
import io
from typing import Any
import uuid

from fastapi import HTTPException, UploadFile, status
from sqlalchemy import desc, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.events import DomainEvent, event_bus
from app.db.models import (
    DistributionTransformer,
    DtLoadingTelemetry,
    Feeder,
    IngestionJob,
    IngestionQuarantineRow,
    MaintenanceLog,
    RepairVendor,
)
from app.modules.auth.service import AuditService
from app.modules.ingestion.adapters import (
    CsvTelemetryAdapter,
    DiscomIS15959MdmsAdapter,
    TelemetrySourceAdapter,
)
from app.modules.nlp.service import nlp_service

VALID_SOURCE_TYPES = {"assets", "telemetry", "mdms_is15959", "maintenance_notes"}

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "assets": ["dt_code", "feeder_code", "rated_kva", "install_date", "winding_type", "lat", "lon"],
    "telemetry": ["dt_code", "ts", "load_kva", "i_r", "i_y", "i_b"],
    "mdms_is15959": ["DTR_CODE", "DATE_TIME", "KVA_TOT", "IR", "IY", "IB"],
    "maintenance_notes": ["dt_code", "raw_work_note"],
}

CSV_TEMPLATES: dict[str, str] = {
    "assets": (
        "dt_code,feeder_code,rated_kva,install_date,winding_type,lat,lon,location_label\n"
        "DT-901,Patia-F04,100,2015-06-12,AL,20.3545,85.8190,Near Patia Petrol Pump\n"
    ),
    "telemetry": (
        "dt_code,ts,load_kva,i_r,i_y,i_b,oil_temp_c,oil_level_pct\n"
        "DT-042,2026-12-10T10:00:00Z,96.5,148.0,126.0,119.0,78.4,62.0\n"
    ),
    "mdms_is15959": (
        "DTR_CODE,DATE_TIME,KVA_TOT,IR,IY,IB,OTI_TEMP,OIL_LVL\n"
        "DT-042,2026-12-10T10:15:00Z,94.2,144.0,125.0,121.0,76.8,63.0\n"
    ),
    "maintenance_notes": (
        "dt_code,logged_at,raw_work_note,is_failure_event,vendor_code\n"
        "DT-042,2026-12-10T09:30:00Z,DTR tank se tel tapak raha hai aur HT fuse uda,false,VND-KALINGA\n"
    ),
}


class IngestionService:
    @staticmethod
    def _compute_phase_unbalance(i_r: float, i_y: float, i_b: float) -> float:
        avg = (i_r + i_y + i_b) / 3.0
        if avg <= 1e-6:
            return 0.0
        max_dev = max(abs(i_r - avg), abs(i_y - avg), abs(i_b - avg))
        return round((max_dev / avg) * 100.0, 2)

    @classmethod
    async def preview_csv(cls, source_type: str, upload: UploadFile) -> dict[str, Any]:
        if source_type not in VALID_SOURCE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported source_type '{source_type}'. Choose from {sorted(VALID_SOURCE_TYPES)}",
            )
        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty")
        text_stream = io.StringIO(raw_bytes.decode("utf-8", errors="replace"))
        reader = csv.DictReader(text_stream)
        if not reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV missing header row")

        cols = [c.strip() for c in reader.fieldnames]
        req_cols = REQUIRED_COLUMNS[source_type]
        missing_cols = [c for c in req_cols if c not in cols]

        sample_rows: list[dict[str, Any]] = []
        total_rows = 0
        for row in reader:
            total_rows += 1
            if len(sample_rows) < 5:
                sample_rows.append(dict(row))

        return {
            "source_type": source_type,
            "filename": upload.filename,
            "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "detected_columns": cols,
            "required_columns": req_cols,
            "missing_columns": missing_cols,
            "schema_valid": len(missing_cols) == 0,
            "estimated_rows": total_rows,
            "sample_rows": sample_rows,
        }

    @classmethod
    async def process_csv_upload(
        cls,
        db: AsyncSession,
        source_type: str,
        upload: UploadFile,
        trigger_rescore: bool = True,
    ) -> dict[str, Any]:
        if source_type not in VALID_SOURCE_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported source_type '{source_type}'. Choose from {sorted(VALID_SOURCE_TYPES)}",
            )

        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty")

        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        text_stream = io.StringIO(raw_bytes.decode("utf-8", errors="replace"))
        reader = csv.DictReader(text_stream)
        if not reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV missing header row")

        job = IngestionJob(
            source_type=source_type,
            filename=upload.filename or f"{source_type}.csv",
            file_sha256=file_hash,
            status="PROCESSING",
        )
        db.add(job)
        await db.flush()

        total_rows = 0
        accepted_rows = 0
        quarantined_rows: list[IngestionQuarantineRow] = []
        affected_dt_ids: set[str] = set()

        if source_type == "assets":
            total_rows, accepted_rows, quarantined_rows = await cls._ingest_assets(db, job.job_id, reader)
        elif source_type in {"telemetry", "mdms_is15959"}:
            adapter: TelemetrySourceAdapter = (
                DiscomIS15959MdmsAdapter() if source_type == "mdms_is15959" else CsvTelemetryAdapter()
            )
            total_rows, accepted_rows, quarantined_rows, affected_dt_ids = await cls._ingest_telemetry(
                db, job.job_id, reader, adapter=adapter
            )
        elif source_type == "maintenance_notes":
            total_rows, accepted_rows, quarantined_rows, affected_dt_ids = await cls._ingest_notes(
                db, job.job_id, reader
            )

        if quarantined_rows:
            db.add_all(quarantined_rows[:500])

        job.total_rows = total_rows
        job.accepted_rows = accepted_rows
        job.quarantined_rows = len(quarantined_rows)
        job.status = "COMPLETED" if len(quarantined_rows) == 0 else "PARTIAL_SUCCESS"
        job.completed_at = datetime.now(UTC)
        job.summary_json = {
            "columns": list(reader.fieldnames),
            "affected_dt_count": len(affected_dt_ids),
            "adapter": "DiscomIS15959MdmsAdapter" if source_type == "mdms_is15959" else f"Csv_{source_type}",
        }
        await AuditService.record(
            db,
            actor="DATA_ADMIN",
            action="CSV_INGESTION",
            entity_type="ingestion_job",
            entity_id=str(job.job_id),
            details={"source_type": source_type, "accepted": accepted_rows, "quarantined": len(quarantined_rows)},
        )
        await db.commit()

        if trigger_rescore and accepted_rows > 0:
            await event_bus.publish(
                DomainEvent(
                    event_type="RESCORE_BATCH",
                    payload={
                        "job_id": str(job.job_id),
                        "source_type": source_type,
                        "dt_ids": list(affected_dt_ids),
                    },
                ),
                enqueue_async=True,
            )

        return {
            "job_id": job.job_id,
            "source_type": job.source_type,
            "filename": job.filename,
            "file_sha256": job.file_sha256,
            "status": job.status,
            "total_rows": job.total_rows,
            "accepted_rows": job.accepted_rows,
            "quarantined_rows": job.quarantined_rows,
            "summary_json": job.summary_json,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
        }

    @classmethod
    async def _ingest_assets(
        cls, db: AsyncSession, job_id: uuid.UUID, reader: csv.DictReader
    ) -> tuple[int, int, list[IngestionQuarantineRow]]:
        feeders = {
            f.feeder_code: f.feeder_id
            for f in (await db.execute(select(Feeder))).scalars().all()
        }
        total = 0
        accepted = 0
        quarantined: list[IngestionQuarantineRow] = []

        for row_num, row in enumerate(reader, start=2):
            total += 1
            try:
                dt_code = (row.get("dt_code") or "").strip()
                feeder_code = (row.get("feeder_code") or "").strip()
                rated_kva = int(row.get("rated_kva") or 0)
                winding = (row.get("winding_type") or "AL").strip().upper()
                lat = float(row.get("lat") or 0.0)
                lon = float(row.get("lon") or 0.0)
                install_dt = datetime.fromisoformat((row.get("install_date") or "").strip()).date()

                if not dt_code or feeder_code not in feeders:
                    raise ValueError(f"Invalid dt_code or unknown feeder_code '{feeder_code}'")
                if rated_kva <= 0 or winding not in {"AL", "CU"}:
                    raise ValueError("Invalid rated_kva or winding_type")
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError("Out-of-range coordinates")

                await db.execute(
                    text(
                        """
                        INSERT INTO distribution_transformers
                            (dt_code, feeder_id, rated_kva, install_date, winding_type, lat, lon, geo_point, location_label)
                        VALUES
                            (:dt_code, :feeder_id, :rated_kva, :install_date, :winding, :lat, :lon,
                             ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography, :label)
                        ON CONFLICT (dt_code) DO UPDATE SET
                            rated_kva = EXCLUDED.rated_kva,
                            lat = EXCLUDED.lat,
                            lon = EXCLUDED.lon,
                            geo_point = EXCLUDED.geo_point,
                            location_label = COALESCE(EXCLUDED.location_label, distribution_transformers.location_label),
                            updated_at = now()
                        """
                    ),
                    {
                        "dt_code": dt_code,
                        "feeder_id": feeders[feeder_code],
                        "rated_kva": rated_kva,
                        "install_date": install_dt,
                        "winding": winding,
                        "lat": lat,
                        "lon": lon,
                        "label": (row.get("location_label") or "").strip() or None,
                    },
                )
                accepted += 1
            except Exception as exc:
                quarantined.append(
                    IngestionQuarantineRow(
                        job_id=job_id,
                        row_number=row_num,
                        raw_payload=dict(row),
                        error_reason=str(exc),
                    )
                )
        return total, accepted, quarantined

    @classmethod
    async def _ingest_telemetry(
        cls,
        db: AsyncSession,
        job_id: uuid.UUID,
        reader: csv.DictReader,
        *,
        adapter: TelemetrySourceAdapter | None = None,
    ) -> tuple[int, int, list[IngestionQuarantineRow], set[str]]:
        adapter = adapter or CsvTelemetryAdapter()
        dt_map = {
            dt.dt_code: (dt.dt_id, dt.rated_kva)
            for dt in (await db.execute(select(DistributionTransformer))).scalars().all()
        }
        total = 0
        accepted = 0
        quarantined: list[IngestionQuarantineRow] = []
        affected_ids: set[str] = set()
        batch: list[dict[str, Any]] = []

        for row_num, row in enumerate(reader, start=2):
            total += 1
            try:
                canonical = adapter.adapt(row)
                if canonical.dt_code not in dt_map:
                    raise ValueError(f"Unknown dt_code '{canonical.dt_code}'")
                dt_id, rated_kva = dt_map[canonical.dt_code]

                load_pct, unbalance, sensor_fault, fault_reason = canonical.check_physical_bounds(rated_kva)
                if sensor_fault:
                    raise ValueError(f"Physical sensor bounds violation: {fault_reason}")

                batch.append(
                    {
                        "dt_id": dt_id,
                        "ts": canonical.ts,
                        "source": canonical.source,
                        "load_kva": canonical.load_kva,
                        "load_pct": load_pct,
                        "i_r": canonical.i_r,
                        "i_y": canonical.i_y,
                        "i_b": canonical.i_b,
                        "phase_unbalance_pct": unbalance,
                        "oil_temp_c": canonical.oil_temp_c,
                        "ambient_temp_c": canonical.ambient_temp_c,
                        "oil_level_pct": canonical.oil_level_pct,
                        "is_anomaly": False,
                        "sensor_fault_flag": False,
                        "sensor_fault_reason": None,
                    }
                )
                affected_ids.add(str(dt_id))
                accepted += 1

                if len(batch) >= 1000:
                    await cls._upsert_telemetry_batch(db, batch)
                    batch.clear()
            except Exception as exc:
                quarantined.append(
                    IngestionQuarantineRow(
                        job_id=job_id,
                        row_number=row_num,
                        raw_payload=dict(row),
                        error_reason=str(exc),
                    )
                )

        if batch:
            await cls._upsert_telemetry_batch(db, batch)

        return total, accepted, quarantined, affected_ids

    @staticmethod
    async def _upsert_telemetry_batch(db: AsyncSession, batch: list[dict[str, Any]]) -> None:
        stmt = pg_insert(DtLoadingTelemetry).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=["dt_id", "ts"],
            set_={
                "load_kva": stmt.excluded.load_kva,
                "load_pct": stmt.excluded.load_pct,
                "i_r": stmt.excluded.i_r,
                "i_y": stmt.excluded.i_y,
                "i_b": stmt.excluded.i_b,
                "phase_unbalance_pct": stmt.excluded.phase_unbalance_pct,
                "oil_temp_c": stmt.excluded.oil_temp_c,
                "ambient_temp_c": stmt.excluded.ambient_temp_c,
                "oil_level_pct": stmt.excluded.oil_level_pct,
                "sensor_fault_flag": stmt.excluded.sensor_fault_flag,
                "sensor_fault_reason": stmt.excluded.sensor_fault_reason,
            },
        )
        await db.execute(stmt)

    @classmethod
    async def _ingest_notes(
        cls, db: AsyncSession, job_id: uuid.UUID, reader: csv.DictReader
    ) -> tuple[int, int, list[IngestionQuarantineRow], set[str]]:
        dt_map = {
            dt.dt_code: dt.dt_id
            for dt in (await db.execute(select(DistributionTransformer))).scalars().all()
        }
        vendor_map = {
            v.vendor_code: v.vendor_id
            for v in (await db.execute(select(RepairVendor))).scalars().all()
        }
        total = 0
        accepted = 0
        quarantined: list[IngestionQuarantineRow] = []
        affected_ids: set[str] = set()
        batch: list[dict[str, Any]] = []

        for row_num, row in enumerate(reader, start=2):
            total += 1
            try:
                dt_code = (row.get("dt_code") or "").strip()
                if dt_code not in dt_map:
                    raise ValueError(f"Unknown dt_code '{dt_code}'")
                dt_id = dt_map[dt_code]

                raw_note = (row.get("raw_work_note") or "").strip()
                if not raw_note:
                    raise ValueError("Empty raw_work_note")

                ts_raw = (row.get("logged_at") or "").strip()
                logged_at = (
                    datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    if ts_raw
                    else datetime.now(UTC)
                )
                if logged_at.tzinfo is None:
                    logged_at = logged_at.replace(tzinfo=UTC)

                parsed = nlp_service.parse(raw_note)
                v_code = (row.get("vendor_code") or "").strip()
                vendor_id = vendor_map.get(v_code) if v_code else None
                is_fail = str(row.get("is_failure_event") or "false").strip().lower() in {"1", "true", "yes"}

                batch.append(
                    {
                        "dt_id": dt_id,
                        "logged_at": logged_at,
                        "source": "CSV_IMPORT",
                        "raw_work_note": raw_note,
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
                affected_ids.add(str(dt_id))
                accepted += 1
            except Exception as exc:
                quarantined.append(
                    IngestionQuarantineRow(
                        job_id=job_id,
                        row_number=row_num,
                        raw_payload=dict(row),
                        error_reason=str(exc),
                    )
                )

        if batch:
            stmt = pg_insert(MaintenanceLog).values(batch).on_conflict_do_nothing(
                constraint="uq_mlog_dedup"
            )
            await db.execute(stmt)

        return total, accepted, quarantined, affected_ids

    @staticmethod
    async def list_jobs(db: AsyncSession, limit: int = 30) -> list[dict[str, Any]]:
        rows = (
            await db.execute(select(IngestionJob).order_by(desc(IngestionJob.created_at)).limit(limit))
        ).scalars().all()
        return [
            {
                "job_id": j.job_id,
                "source_type": j.source_type,
                "filename": j.filename,
                "file_sha256": j.file_sha256,
                "status": j.status,
                "total_rows": j.total_rows,
                "accepted_rows": j.accepted_rows,
                "quarantined_rows": j.quarantined_rows,
                "summary_json": j.summary_json,
                "created_at": j.created_at,
                "completed_at": j.completed_at,
            }
            for j in rows
        ]

    @staticmethod
    async def get_job(db: AsyncSession, job_id: uuid.UUID) -> dict[str, Any]:
        job = (
            await db.execute(select(IngestionJob).where(IngestionJob.job_id == job_id))
        ).scalar_one_or_none()
        if job is None:
            raise HTTPException(status_code=404, detail="Ingestion job not found")
        return {
            "job_id": job.job_id,
            "source_type": job.source_type,
            "filename": job.filename,
            "file_sha256": job.file_sha256,
            "status": job.status,
            "total_rows": job.total_rows,
            "accepted_rows": job.accepted_rows,
            "quarantined_rows": job.quarantined_rows,
            "summary_json": job.summary_json,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
        }

    @staticmethod
    async def get_quarantine_rows(db: AsyncSession, job_id: uuid.UUID) -> list[dict[str, Any]]:
        rows = (
            await db.execute(
                select(IngestionQuarantineRow)
                .where(IngestionQuarantineRow.job_id == job_id)
                .order_by(IngestionQuarantineRow.row_number.asc())
                .limit(200)
            )
        ).scalars().all()
        return [
            {
                "id": r.id,
                "row_number": r.row_number,
                "raw_payload": r.raw_payload,
                "error_reason": r.error_reason,
            }
            for r in rows
        ]
