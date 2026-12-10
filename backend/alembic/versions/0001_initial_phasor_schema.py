"""Initial PHASOR schema with TimescaleDB hypertable, compression, continuous aggregates & PostGIS

Revision ID: 0001_initial_phasor
Revises:
Create Date: 2026-12-10 12:08:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geography
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_phasor"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Enable Extensions
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto;")
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb;")
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis;")

    # 2. Subdivisions
    op.create_table(
        "subdivisions",
        sa.Column("subdivision_code", sa.String(32), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("division_name", sa.String(120), nullable=False),
        sa.Column("circle_zone", sa.String(120), nullable=False),
        sa.Column("state_discom", sa.String(80), nullable=False, server_default="TPCODL"),
        sa.Column("depot_lat", sa.Float, nullable=True),
        sa.Column("depot_lon", sa.Float, nullable=True),
        sa.Column("depot_point", Geography(geometry_type="POINT", srid=4326), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )

    # 3. Feeders (11 kV)
    op.create_table(
        "feeders",
        sa.Column("feeder_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("subdivision_code", sa.String(32), sa.ForeignKey("subdivisions.subdivision_code", ondelete="RESTRICT"), nullable=False),
        sa.Column("feeder_code", sa.String(40), unique=True, nullable=False),
        sa.Column("feeder_name", sa.String(120), nullable=False),
        sa.Column("voltage_kv", sa.Numeric(5, 2), nullable=False, server_default="11.0"),
        sa.Column("circle_zone", sa.String(120), nullable=False),
        sa.Column("substation_name", sa.String(120), nullable=True),
        sa.Column("route_geom", Geography(geometry_type="LINESTRING", srid=4326), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("idx_feeders_subdivision", "feeders", ["subdivision_code"])

    # 4. Repair Vendors
    op.create_table(
        "repair_vendors",
        sa.Column("vendor_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("vendor_code", sa.String(32), unique=True, nullable=False),
        sa.Column("name", sa.String(150), nullable=False),
        sa.Column("contact_phone", sa.String(24), nullable=True),
        sa.Column("total_repairs", sa.Integer, nullable=False, server_default="0"),
        sa.Column("repeat_failures_90d", sa.Integer, nullable=False, server_default="0"),
        sa.Column("quality_score", sa.Float, nullable=False, server_default="100.0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )

    # 5. Crews
    op.create_table(
        "crews",
        sa.Column("crew_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("subdivision_code", sa.String(32), sa.ForeignKey("subdivisions.subdivision_code", ondelete="RESTRICT"), nullable=False),
        sa.Column("crew_code", sa.String(32), unique=True, nullable=False),
        sa.Column("lead_name", sa.String(120), nullable=False),
        sa.Column("phone", sa.String(24), nullable=False),
        sa.Column("telegram_chat_id", sa.String(64), nullable=True),
        sa.Column("whatsapp_number", sa.String(24), nullable=True),
        sa.Column("current_lat", sa.Float, nullable=True),
        sa.Column("current_lon", sa.Float, nullable=True),
        sa.Column("current_point", Geography(geometry_type="POINT", srid=4326), nullable=True),
        sa.Column("active_order_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("is_available", sa.Boolean, nullable=False, server_default=sa.text("TRUE")),
        sa.Column("preferred_lang", sa.String(12), nullable=False, server_default="hi"),
    )
    op.create_index("idx_crews_subdiv_avail", "crews", ["subdivision_code", "is_available"])

    # 6. Distribution Transformers
    op.create_table(
        "distribution_transformers",
        sa.Column("dt_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("dt_code", sa.String(40), unique=True, nullable=False),
        sa.Column("feeder_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("feeders.feeder_id", ondelete="RESTRICT"), nullable=False),
        sa.Column("rated_kva", sa.Integer, nullable=False),
        sa.Column("install_date", sa.Date, nullable=False),
        sa.Column("winding_type", sa.String(8), nullable=False, server_default="AL"),
        sa.Column("cooling_type", sa.String(16), nullable=False, server_default="ONAN"),
        sa.Column("manufacturer", sa.String(80), nullable=True),
        sa.Column("last_repair_vendor_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("repair_vendors.vendor_id"), nullable=True),
        sa.Column("last_repaired_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lat", sa.Float, nullable=False),
        sa.Column("lon", sa.Float, nullable=False),
        sa.Column("geo_point", Geography(geometry_type="POINT", srid=4326), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="ACTIVE"),
        sa.Column("iot_node_id", sa.String(64), unique=True, nullable=True),
        sa.Column("iot_last_seen_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("replacement_cost_inr", sa.Numeric(12, 2), nullable=False, server_default="280000.00"),
        sa.Column("criticality_weight", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("consumers_connected", sa.Integer, nullable=False, server_default="85"),
        sa.Column("location_label", sa.String(160), nullable=True),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("rated_kva > 0", name="ck_dt_rated_kva_pos"),
        sa.CheckConstraint("winding_type IN ('AL', 'CU')", name="ck_dt_winding_type"),
        sa.CheckConstraint("status IN ('ACTIVE', 'MAINTENANCE', 'FAILED', 'DECOMMISSIONED')", name="ck_dt_status"),
    )
    op.create_index("idx_dt_feeder_status", "distribution_transformers", ["feeder_id", "status"])
    op.create_index(
        "idx_dt_iot_node",
        "distribution_transformers",
        ["iot_node_id"],
        postgresql_where=sa.text("iot_node_id IS NOT NULL"),
    )

    # 7. DT Loading Telemetry (TimescaleDB Hypertable)
    op.create_table(
        "dt_loading_telemetry",
        sa.Column("dt_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source", sa.String(16), nullable=False, server_default="CSV"),
        sa.Column("load_kva", sa.Float, nullable=False),
        sa.Column("load_pct", sa.Float, nullable=False),
        sa.Column("i_r", sa.Float, nullable=False),
        sa.Column("i_y", sa.Float, nullable=False),
        sa.Column("i_b", sa.Float, nullable=False),
        sa.Column("i_neutral", sa.Float, nullable=True),
        sa.Column("v_ln_avg", sa.Float, nullable=True),
        sa.Column("phase_unbalance_pct", sa.Float, nullable=False),
        sa.Column("oil_temp_c", sa.Float, nullable=True),
        sa.Column("ambient_temp_c", sa.Float, nullable=True),
        sa.Column("oil_level_pct", sa.Float, nullable=True),
        sa.Column("vibration_rms", sa.Float, nullable=True),
        sa.Column("is_anomaly", sa.Boolean, nullable=False, server_default=sa.text("FALSE")),
        sa.Column("anomaly_score", sa.Float, nullable=True),
        sa.PrimaryKeyConstraint("dt_id", "ts"),
        sa.CheckConstraint("source IN ('CSV', 'IOT_HTTP', 'IOT_MQTT', 'BACKFILL')", name="ck_tel_source"),
        sa.CheckConstraint("load_kva >= 0 AND load_pct >= 0", name="ck_tel_load_nonneg"),
    )
    op.create_index("idx_tel_dt_ts_desc", "dt_loading_telemetry", ["dt_id", sa.text("ts DESC")])

    # Convert to TimescaleDB Hypertable (7-day chunks) & enable compression (>30 days)
    op.execute(
        "SELECT create_hypertable('dt_loading_telemetry', 'ts', chunk_time_interval => INTERVAL '7 days', if_not_exists => TRUE);"
    )
    op.execute(
        """
        ALTER TABLE dt_loading_telemetry SET (
            timescaledb.compress = true,
            timescaledb.compress_segmentby = 'dt_id',
            timescaledb.compress_orderby = 'ts DESC'
        );
        """
    )
    op.execute("SELECT add_compression_policy('dt_loading_telemetry', INTERVAL '30 days', if_not_exists => TRUE);")

    # 8. Maintenance Logs (NLP + Work Notes + Ground Truth)
    op.create_table(
        "maintenance_logs",
        sa.Column("log_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("dt_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"), nullable=False),
        sa.Column("logged_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("source", sa.String(24), nullable=False, server_default="CSV_IMPORT"),
        sa.Column("raw_work_note", sa.Text, nullable=False),
        sa.Column("normalized_note", sa.Text, nullable=True),
        sa.Column("nlp_fault_tags", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("fault_categories", postgresql.ARRAY(sa.String(40)), nullable=False, server_default=sa.text("'{}'::text[]")),
        sa.Column("severity_score", sa.Float, nullable=False, server_default="0.0"),
        sa.Column("embedding_pca8", postgresql.ARRAY(sa.Float), nullable=True),
        sa.Column("repair_vendor_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("repair_vendors.vendor_id"), nullable=True),
        sa.Column("is_failure_event", sa.Boolean, nullable=False, server_default=sa.text("FALSE")),
        sa.Column("is_resolved", sa.Boolean, nullable=False, server_default=sa.text("FALSE")),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("note_hash", sa.String(64), nullable=False),
        sa.CheckConstraint("source IN ('CSV_IMPORT', 'FIELD_PWA', 'ENGINEER_NOTE', 'HISTORICAL_FAILURE')", name="ck_mlog_source"),
        sa.UniqueConstraint("dt_id", "logged_at", "note_hash", name="uq_mlog_dedup"),
    )
    op.create_index("idx_mlog_dt_logged_desc", "maintenance_logs", ["dt_id", sa.text("logged_at DESC")])
    op.create_index("idx_mlog_fault_tags_gin", "maintenance_logs", ["nlp_fault_tags"], postgresql_using="gin")
    op.create_index("idx_mlog_categories_gin", "maintenance_logs", ["fault_categories"], postgresql_using="gin")

    # 9. Risk Predictions
    op.create_table(
        "risk_predictions",
        sa.Column("prediction_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("dt_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_version", sa.String(40), nullable=False),
        sa.Column("scored_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("prob_30d", sa.Float, nullable=False),
        sa.Column("prob_60d", sa.Float, nullable=False),
        sa.Column("prob_90d", sa.Float, nullable=False),
        sa.Column("rul_days_p50", sa.Float, nullable=True),
        sa.Column("composite_priority_score", sa.Float, nullable=False),
        sa.Column("risk_band", sa.String(12), nullable=False),
        sa.Column("subdivision_rank", sa.Integer, nullable=True),
        sa.Column("shap_drivers", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("feature_snapshot", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("est_avoided_cost_inr", sa.Numeric(12, 2), nullable=False),
        sa.Column("trigger_source", sa.String(24), nullable=False, server_default="BATCH_ML"),
        sa.Column("is_latest", sa.Boolean, nullable=False, server_default=sa.text("TRUE")),
        sa.CheckConstraint("prob_30d BETWEEN 0 AND 1", name="ck_prob30"),
        sa.CheckConstraint("prob_60d BETWEEN 0 AND 1", name="ck_prob60"),
        sa.CheckConstraint("prob_90d BETWEEN 0 AND 1", name="ck_prob90"),
        sa.CheckConstraint("risk_band IN ('CRITICAL', 'HIGH', 'WATCH', 'HEALTHY')", name="ck_risk_band"),
    )
    op.create_index("idx_risk_scored_prob", "risk_predictions", [sa.text("scored_at DESC"), sa.text("prob_30d DESC")])
    op.create_index(
        "idx_risk_latest_priority",
        "risk_predictions",
        [sa.text("composite_priority_score DESC"), sa.text("prob_30d DESC")],
        postgresql_where=sa.text("is_latest = TRUE"),
    )
    op.create_index(
        "uq_risk_latest_dt",
        "risk_predictions",
        ["dt_id"],
        unique=True,
        postgresql_where=sa.text("is_latest = TRUE"),
    )

    # 10. Dispatch Work Orders (with ACID concurrency lock)
    op.create_table(
        "dispatch_work_orders",
        sa.Column("order_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("dt_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("distribution_transformers.dt_id", ondelete="RESTRICT"), nullable=False),
        sa.Column("prediction_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("risk_predictions.prediction_id"), nullable=True),
        sa.Column("assigned_crew_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("crews.crew_id"), nullable=True),
        sa.Column("priority_rank", sa.Integer, nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="OPEN"),
        sa.Column("checklist_items", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("recommended_spares", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("field_outcome", sa.String(24), nullable=True),
        sa.Column("lineman_notes", sa.Text, nullable=True),
        sa.Column("lineman_voice_lang", sa.String(12), nullable=True),
        sa.Column("photo_urls", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("dispatched_by", sa.String(80), nullable=True),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("avoided_cost_verified_inr", sa.Numeric(12, 2), nullable=True),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint(
            "status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS', 'VERIFIED_CLOSED', 'FALSE_ALARM_CLOSED', 'CANCELLED')",
            name="ck_wo_status",
        ),
        sa.CheckConstraint(
            "field_outcome IS NULL OR field_outcome IN ('FAULT_FOUND', 'PREVENTED', 'FALSE_ALARM', 'ESCALATED')",
            name="ck_wo_outcome",
        ),
    )
    op.create_index(
        "uq_active_work_order_per_dt",
        "dispatch_work_orders",
        ["dt_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS')"),
    )
    op.create_index("idx_wo_crew_status", "dispatch_work_orders", ["assigned_crew_id", "status"])

    # 11. Ingestion Jobs & Quarantine
    op.create_table(
        "ingestion_jobs",
        sa.Column("job_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("file_sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="PENDING"),
        sa.Column("total_rows", sa.Integer, nullable=False, server_default="0"),
        sa.Column("accepted_rows", sa.Integer, nullable=False, server_default="0"),
        sa.Column("quarantined_rows", sa.Integer, nullable=False, server_default="0"),
        sa.Column("summary_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("idx_ing_sha", "ingestion_jobs", ["file_sha256"])

    op.create_table(
        "ingestion_quarantine_rows",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("ingestion_jobs.job_id", ondelete="CASCADE"), nullable=False),
        sa.Column("row_number", sa.Integer, nullable=False),
        sa.Column("raw_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("error_reason", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("idx_quarantine_job", "ingestion_quarantine_rows", ["job_id"])

    # 12. Idempotency Records
    op.create_table(
        "idempotency_records",
        sa.Column("idempotency_key", sa.String(128), primary_key=True),
        sa.Column("endpoint", sa.String(120), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("response_status", sa.Integer, nullable=False),
        sa.Column("response_body", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now() + interval '7 days'")),
    )

    # 13. Model Registry Runs
    op.create_table(
        "model_registry_runs",
        sa.Column("run_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("model_version", sa.String(40), unique=True, nullable=False),
        sa.Column("trained_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("sample_count", sa.Integer, nullable=False),
        sa.Column("failure_events_count", sa.Integer, nullable=False),
        sa.Column("censored_ratio", sa.Float, nullable=False),
        sa.Column("recall_at_top_10_pct", sa.Float, nullable=False),
        sa.Column("baseline_age_recall_at_10_pct", sa.Float, nullable=False),
        sa.Column("lift_at_10_pct", sa.Float, nullable=False),
        sa.Column("concordance_index", sa.Float, nullable=False),
        sa.Column("roc_auc_30d", sa.Float, nullable=False),
        sa.Column("metrics_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("artifact_path", sa.String(255), nullable=True),
    )

    # 14. TimescaleDB Continuous Aggregate for fast hourly/rolling 7d/30d/90d ML features & sparklines
    with op.get_context().autocommit_block():
        op.execute(
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS dt_hourly_telemetry_cagg
            WITH (timescaledb.continuous) AS
            SELECT
                dt_id,
                time_bucket(INTERVAL '1 hour', ts) AS bucket,
                AVG(load_pct) AS avg_load_pct,
                MAX(load_pct) AS max_load_pct,
                AVG(phase_unbalance_pct) AS avg_unbalance_pct,
                MAX(phase_unbalance_pct) AS max_unbalance_pct,
                MAX(oil_temp_c) AS max_oil_temp_c,
                MIN(oil_level_pct) AS min_oil_level_pct,
                SUM(CASE WHEN load_pct >= 85.0 THEN 1 ELSE 0 END) AS slots_above_85,
                SUM(CASE WHEN load_pct >= 100.0 THEN 1 ELSE 0 END) AS slots_above_100,
                COUNT(*) AS sample_count
            FROM dt_loading_telemetry
            GROUP BY dt_id, time_bucket(INTERVAL '1 hour', ts)
            WITH NO DATA;
            """
        )
        op.execute(
            """
            SELECT add_continuous_aggregate_policy(
                'dt_hourly_telemetry_cagg',
                start_offset => INTERVAL '90 days',
                end_offset => INTERVAL '1 hour',
                schedule_interval => INTERVAL '15 minutes',
                if_not_exists => TRUE
            );
            """
        )


def downgrade() -> None:
    op.execute("DROP MATERIALIZED VIEW IF EXISTS dt_hourly_telemetry_cagg CASCADE;")
    op.drop_table("model_registry_runs")
    op.drop_table("idempotency_records")
    op.drop_table("ingestion_quarantine_rows")
    op.drop_table("ingestion_jobs")
    op.drop_table("dispatch_work_orders")
    op.drop_table("risk_predictions")
    op.drop_table("maintenance_logs")
    op.drop_table("dt_loading_telemetry")
    op.drop_table("distribution_transformers")
    op.drop_table("crews")
    op.drop_table("repair_vendors")
    op.drop_table("feeders")
    op.drop_table("subdivisions")
