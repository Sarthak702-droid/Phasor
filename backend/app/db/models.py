import uuid
from datetime import date, datetime
from typing import Any

from geoalchemy2 import Geography
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class UserAccount(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    subdivision_code: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("subdivisions.subdivision_code"), nullable=True
    )
    crew_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("crews.crew_id"), nullable=True
    )
    password_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        CheckConstraint(
            "role IN ('SUBDIV_ENGINEER', 'FIELD_LINEMAN', 'OPS_HEAD', 'DATA_ADMIN')",
            name="ck_user_role",
        ),
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"

    audit_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    actor: Mapped[str] = mapped_column(String(80), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(40), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(64), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        Index("idx_audit_entity", "entity_type", "entity_id", text("created_at DESC")),
        Index("idx_audit_details_gin", "details", postgresql_using="gin"),
    )


class Subdivision(Base):
    __tablename__ = "subdivisions"

    subdivision_code: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    division_name: Mapped[str] = mapped_column(String(120), nullable=False)
    circle_zone: Mapped[str] = mapped_column(String(120), nullable=False)
    state_discom: Mapped[str] = mapped_column(String(80), nullable=False, default="TPCODL")
    depot_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    depot_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    depot_point: Mapped[Any | None] = mapped_column(
        Geography(geometry_type="POINT", srid=4326), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    feeders: Mapped[list["Feeder"]] = relationship(back_populates="subdivision")
    crews: Mapped[list["Crew"]] = relationship(back_populates="subdivision")


class Feeder(Base):
    __tablename__ = "feeders"

    feeder_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    subdivision_code: Mapped[str] = mapped_column(
        String(32), ForeignKey("subdivisions.subdivision_code", ondelete="RESTRICT"), nullable=False
    )
    feeder_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    feeder_name: Mapped[str] = mapped_column(String(120), nullable=False)
    voltage_kv: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False, default=11.0)
    circle_zone: Mapped[str] = mapped_column(String(120), nullable=False)
    substation_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    route_geom: Mapped[Any | None] = mapped_column(
        Geography(geometry_type="LINESTRING", srid=4326), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    subdivision: Mapped["Subdivision"] = relationship(back_populates="feeders")
    transformers: Mapped[list["DistributionTransformer"]] = relationship(back_populates="feeder")

    __table_args__ = (
        Index("idx_feeders_subdivision", "subdivision_code"),
    )


class RepairVendor(Base):
    __tablename__ = "repair_vendors"

    vendor_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    vendor_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    contact_phone: Mapped[str | None] = mapped_column(String(24), nullable=True)
    total_repairs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    repeat_failures_90d: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )


class Crew(Base):
    __tablename__ = "crews"

    crew_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    subdivision_code: Mapped[str] = mapped_column(
        String(32), ForeignKey("subdivisions.subdivision_code", ondelete="RESTRICT"), nullable=False
    )
    crew_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    lead_name: Mapped[str] = mapped_column(String(120), nullable=False)
    phone: Mapped[str] = mapped_column(String(24), nullable=False)
    telegram_chat_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    whatsapp_number: Mapped[str | None] = mapped_column(String(24), nullable=True)
    current_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    current_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    current_point: Mapped[Any | None] = mapped_column(
        Geography(geometry_type="POINT", srid=4326), nullable=True
    )
    active_order_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    preferred_lang: Mapped[str] = mapped_column(String(12), nullable=False, default="hi")

    subdivision: Mapped["Subdivision"] = relationship(back_populates="crews")

    __table_args__ = (
        Index("idx_crews_subdiv_avail", "subdivision_code", "is_available"),
    )


class DistributionTransformer(Base):
    __tablename__ = "distribution_transformers"

    dt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    dt_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    feeder_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("feeders.feeder_id", ondelete="RESTRICT"), nullable=False
    )
    rated_kva: Mapped[int] = mapped_column(Integer, nullable=False)
    install_date: Mapped[date] = mapped_column(Date, nullable=False)
    winding_type: Mapped[str] = mapped_column(String(8), nullable=False, default="AL")
    cooling_type: Mapped[str] = mapped_column(String(16), nullable=False, default="ONAN")
    manufacturer: Mapped[str | None] = mapped_column(String(80), nullable=True)
    last_repair_vendor_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("repair_vendors.vendor_id"), nullable=True
    )
    last_repaired_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    geo_point: Mapped[Any] = mapped_column(
        Geography(geometry_type="POINT", srid=4326), nullable=False
    )
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="ACTIVE")
    iot_node_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    iot_last_seen_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    replacement_cost_inr: Mapped[float] = mapped_column(
        Numeric(12, 2), nullable=False, default=280000.00
    )
    criticality_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    consumers_connected: Mapped[int] = mapped_column(Integer, nullable=False, default=85)
    location_label: Mapped[str | None] = mapped_column(String(160), nullable=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    feeder: Mapped["Feeder"] = relationship(back_populates="transformers")
    last_repair_vendor: Mapped["RepairVendor | None"] = relationship()

    __table_args__ = (
        CheckConstraint("rated_kva > 0", name="ck_dt_rated_kva_pos"),
        CheckConstraint("winding_type IN ('AL', 'CU')", name="ck_dt_winding_type"),
        CheckConstraint(
            "status IN ('ACTIVE', 'MAINTENANCE', 'FAILED', 'DECOMMISSIONED')",
            name="ck_dt_status",
        ),
        Index("idx_dt_feeder_status", "feeder_id", "status"),
        Index(
            "idx_dt_iot_node",
            "iot_node_id",
            postgresql_where=text("iot_node_id IS NOT NULL"),
        ),
    )


class DtLoadingTelemetry(Base):
    """TimescaleDB Hypertable partitioned by `ts` (7-day chunks, compressed >30d)."""

    __tablename__ = "dt_loading_telemetry"

    dt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"),
        primary_key=True,
    )
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="CSV")
    load_kva: Mapped[float] = mapped_column(Float, nullable=False)
    load_pct: Mapped[float] = mapped_column(Float, nullable=False)
    i_r: Mapped[float] = mapped_column(Float, nullable=False)
    i_y: Mapped[float] = mapped_column(Float, nullable=False)
    i_b: Mapped[float] = mapped_column(Float, nullable=False)
    i_neutral: Mapped[float | None] = mapped_column(Float, nullable=True)
    v_ln_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    phase_unbalance_pct: Mapped[float] = mapped_column(Float, nullable=False)
    oil_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    ambient_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    oil_level_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    vibration_rms: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_fault_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sensor_fault_reason: Mapped[str | None] = mapped_column(String(120), nullable=True)

    __table_args__ = (
        CheckConstraint(
            "source IN ('CSV', 'IOT_HTTP', 'IOT_MQTT', 'BACKFILL')", name="ck_tel_source"
        ),
        CheckConstraint("load_kva >= 0 AND load_pct >= 0", name="ck_tel_load_nonneg"),
        Index("idx_tel_dt_ts_desc", "dt_id", text("ts DESC")),
    )


class IoTAlertEvent(Base):
    __tablename__ = "iot_alert_events"

    alert_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    dt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"),
        nullable=False,
    )
    iot_node_id: Mapped[str] = mapped_column(String(64), nullable=False)
    alert_type: Mapped[str] = mapped_column(String(40), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="CRITICAL")
    trigger_metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    acknowledged_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        Index("idx_iot_alert_dt_created", "dt_id", text("created_at DESC")),
    )


class MaintenanceLog(Base):
    __tablename__ = "maintenance_logs"

    log_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    dt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"),
        nullable=False,
    )
    logged_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    source: Mapped[str] = mapped_column(String(24), nullable=False, default="CSV_IMPORT")
    raw_work_note: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    nlp_fault_tags: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    fault_categories: Mapped[list[str]] = mapped_column(
        ARRAY(String(40)), nullable=False, server_default=text("'{}'::text[]")
    )
    severity_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    embedding_pca8: Mapped[list[float] | None] = mapped_column(
        ARRAY(Float), nullable=True
    )
    repair_vendor_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("repair_vendors.vendor_id"), nullable=True
    )
    is_failure_event: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    note_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    __table_args__ = (
        CheckConstraint(
            "source IN ('CSV_IMPORT', 'FIELD_PWA', 'ENGINEER_NOTE', 'HISTORICAL_FAILURE')",
            name="ck_mlog_source",
        ),
        Index("idx_mlog_dt_logged_desc", "dt_id", text("logged_at DESC")),
        Index("idx_mlog_fault_tags_gin", "nlp_fault_tags", postgresql_using="gin"),
        Index("idx_mlog_categories_gin", "fault_categories", postgresql_using="gin"),
        UniqueConstraint("dt_id", "logged_at", "note_hash", name="uq_mlog_dedup"),
    )


class RiskPrediction(Base):
    __tablename__ = "risk_predictions"

    prediction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    dt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"),
        nullable=False,
    )
    model_version: Mapped[str] = mapped_column(String(40), nullable=False)
    scored_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    prob_30d: Mapped[float] = mapped_column(Float, nullable=False)
    prob_60d: Mapped[float] = mapped_column(Float, nullable=False)
    prob_90d: Mapped[float] = mapped_column(Float, nullable=False)
    rul_days_p50: Mapped[float | None] = mapped_column(Float, nullable=True)
    composite_priority_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(12), nullable=False)
    subdivision_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shap_drivers: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    feature_snapshot: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    est_avoided_cost_inr: Mapped[float] = mapped_column(Numeric(12, 2), nullable=False)
    trigger_source: Mapped[str] = mapped_column(String(24), nullable=False, default="BATCH_ML")
    is_latest: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Spec §4.3 risk snapshot fields (migration 0004)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_tier: Mapped[str | None] = mapped_column(String(12), nullable=True)
    hazard_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated_days_to_failure: Mapped[int | None] = mapped_column(Integer, nullable=True)
    anomaly_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    __table_args__ = (
        CheckConstraint("prob_30d BETWEEN 0 AND 1", name="ck_prob30"),
        CheckConstraint("prob_60d BETWEEN 0 AND 1", name="ck_prob60"),
        CheckConstraint("prob_90d BETWEEN 0 AND 1", name="ck_prob90"),
        CheckConstraint(
            "risk_band IN ('CRITICAL', 'HIGH', 'WATCH', 'HEALTHY')", name="ck_risk_band"
        ),
        Index("idx_risk_scored_prob", text("scored_at DESC"), text("prob_30d DESC")),
        Index(
            "idx_risk_latest_priority",
            text("composite_priority_score DESC"),
            text("prob_30d DESC"),
            postgresql_where=text("is_latest = TRUE"),
        ),
        Index(
            "uq_risk_latest_dt",
            "dt_id",
            unique=True,
            postgresql_where=text("is_latest = TRUE"),
        ),
    )


class DispatchWorkOrder(Base):
    __tablename__ = "dispatch_work_orders"

    order_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    dt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("distribution_transformers.dt_id", ondelete="RESTRICT"),
        nullable=False,
    )
    prediction_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("risk_predictions.prediction_id"), nullable=True
    )
    assigned_crew_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("crews.crew_id"), nullable=True
    )
    priority_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="OPEN")
    checklist_items: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    recommended_spares: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    field_outcome: Mapped[str | None] = mapped_column(String(24), nullable=True)
    lineman_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    lineman_voice_lang: Mapped[str | None] = mapped_column(String(12), nullable=True)
    photo_urls: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    dispatched_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    avoided_cost_verified_inr: Mapped[float | None] = mapped_column(
        Numeric(12, 2), nullable=True
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS', 'VERIFIED_CLOSED', 'FALSE_ALARM_CLOSED', 'CANCELLED')",
            name="ck_wo_status",
        ),
        CheckConstraint(
            "field_outcome IS NULL OR field_outcome IN ('FAULT_FOUND', 'PREVENTED', 'FALSE_ALARM', 'ESCALATED')",
            name="ck_wo_outcome",
        ),
        Index(
            "uq_active_work_order_per_dt",
            "dt_id",
            unique=True,
            postgresql_where=text("status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS')"),
        ),
        Index("idx_wo_crew_status", "assigned_crew_id", "status"),
    )


class DispatchNotification(Base):
    __tablename__ = "dispatch_notifications"

    notification_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    order_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("dispatch_work_orders.order_id", ondelete="CASCADE"),
        nullable=False,
    )
    crew_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("crews.crew_id"), nullable=False
    )
    channel: Mapped[str] = mapped_column(String(24), nullable=False)
    recipient: Mapped[str] = mapped_column(String(80), nullable=False)
    deep_link_url: Mapped[str] = mapped_column(Text, nullable=False)
    gmaps_url: Mapped[str] = mapped_column(Text, nullable=False)
    message_text: Mapped[str] = mapped_column(Text, nullable=False)
    delivery_status: Mapped[str] = mapped_column(String(24), nullable=False, default="DISPATCHED")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        CheckConstraint("channel IN ('WHATSAPP', 'TELEGRAM', 'PWA_PUSH')", name="ck_notif_channel"),
        Index("idx_notif_order", "order_id"),
    )


class WorkOrderPhoto(Base):
    __tablename__ = "work_order_photos"

    photo_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    order_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("dispatch_work_orders.order_id", ondelete="CASCADE"),
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    caption: Mapped[str | None] = mapped_column(String(255), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        Index("idx_wo_photo_order", "order_id"),
    )


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"

    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="PENDING")
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    accepted_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    quarantined_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_ing_sha", "file_sha256"),
    )


class IngestionQuarantineRow(Base):
    __tablename__ = "ingestion_quarantine_rows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ingestion_jobs.job_id", ondelete="CASCADE"), nullable=False
    )
    row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    error_reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    __table_args__ = (
        Index("idx_quarantine_job", "job_id"),
    )


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_records"

    idempotency_key: Mapped[str] = mapped_column(String(128), primary_key=True)
    endpoint: Mapped[str] = mapped_column(String(120), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    response_status: Mapped[int] = mapped_column(Integer, nullable=False)
    response_body: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now() + interval '7 days'")
    )


class ModelRegistryRun(Base):
    __tablename__ = "model_registry_runs"

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_version: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    failure_events_count: Mapped[int] = mapped_column(Integer, nullable=False)
    censored_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    recall_at_top_10_pct: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_age_recall_at_10_pct: Mapped[float] = mapped_column(Float, nullable=False)
    lift_at_10_pct: Mapped[float] = mapped_column(Float, nullable=False)
    concordance_index: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc_30d: Mapped[float] = mapped_column(Float, nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    artifact_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
