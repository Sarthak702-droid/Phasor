"""Add users, audit_logs, iot_alert_events, dispatch_notifications, work_order_photos

Revision ID: 0002_complete_features
Revises: 0001_initial_phasor
Create Date: 2026-12-10 12:26:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_complete_features"
down_revision: Union[str, None] = "0001_initial_phasor"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("username", sa.String(64), unique=True, nullable=False),
        sa.Column("full_name", sa.String(120), nullable=False),
        sa.Column("role", sa.String(32), nullable=False),
        sa.Column("subdivision_code", sa.String(32), sa.ForeignKey("subdivisions.subdivision_code"), nullable=True),
        sa.Column("crew_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("crews.crew_id"), nullable=True),
        sa.Column("password_hash", sa.String(128), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("TRUE")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("role IN ('SUBDIV_ENGINEER', 'FIELD_LINEMAN', 'OPS_HEAD', 'DATA_ADMIN')", name="ck_user_role"),
    )

    op.create_table(
        "audit_logs",
        sa.Column("audit_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("actor", sa.String(80), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("entity_type", sa.String(40), nullable=False),
        sa.Column("entity_id", sa.String(64), nullable=False),
        sa.Column("details", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("idx_audit_entity", "audit_logs", ["entity_type", "entity_id", sa.text("created_at DESC")])
    op.create_index("idx_audit_details_gin", "audit_logs", ["details"], postgresql_using="gin")

    op.create_table(
        "iot_alert_events",
        sa.Column("alert_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("dt_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("distribution_transformers.dt_id", ondelete="CASCADE"), nullable=False),
        sa.Column("iot_node_id", sa.String(64), nullable=False),
        sa.Column("alert_type", sa.String(40), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False, server_default="CRITICAL"),
        sa.Column("trigger_metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("acknowledged", sa.Boolean, nullable=False, server_default=sa.text("FALSE")),
        sa.Column("acknowledged_by", sa.String(80), nullable=True),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("idx_iot_alert_dt_created", "iot_alert_events", ["dt_id", sa.text("created_at DESC")])

    op.create_table(
        "dispatch_notifications",
        sa.Column("notification_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("order_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("dispatch_work_orders.order_id", ondelete="CASCADE"), nullable=False),
        sa.Column("crew_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("crews.crew_id"), nullable=False),
        sa.Column("channel", sa.String(24), nullable=False),
        sa.Column("recipient", sa.String(80), nullable=False),
        sa.Column("deep_link_url", sa.Text, nullable=False),
        sa.Column("gmaps_url", sa.Text, nullable=False),
        sa.Column("message_text", sa.Text, nullable=False),
        sa.Column("delivery_status", sa.String(24), nullable=False, server_default="DISPATCHED"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("channel IN ('WHATSAPP', 'TELEGRAM', 'PWA_PUSH')", name="ck_notif_channel"),
    )
    op.create_index("idx_notif_order", "dispatch_notifications", ["order_id"])

    op.create_table(
        "work_order_photos",
        sa.Column("photo_id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("order_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("dispatch_work_orders.order_id", ondelete="CASCADE"), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("content_type", sa.String(64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer, nullable=False),
        sa.Column("storage_path", sa.String(512), nullable=False),
        sa.Column("caption", sa.String(255), nullable=True),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("idx_wo_photo_order", "work_order_photos", ["order_id"])


def downgrade() -> None:
    op.drop_table("work_order_photos")
    op.drop_table("dispatch_notifications")
    op.drop_table("iot_alert_events")
    op.drop_table("audit_logs")
    op.drop_table("users")
