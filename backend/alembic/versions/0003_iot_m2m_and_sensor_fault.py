"""Add sensor_fault_flag & sensor_fault_reason quarantine columns on dt_loading_telemetry."""

from alembic import op
import sqlalchemy as sa


revision = "0003_iot_m2m_sensor_fault"
down_revision = "0002_complete_features"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "dt_loading_telemetry",
        sa.Column("sensor_fault_flag", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.add_column(
        "dt_loading_telemetry",
        sa.Column("sensor_fault_reason", sa.String(length=120), nullable=True),
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_tel_sensor_fault
        ON dt_loading_telemetry (dt_id, ts DESC)
        WHERE sensor_fault_flag = TRUE;
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_tel_sensor_fault;")
    op.drop_column("dt_loading_telemetry", "sensor_fault_reason")
    op.drop_column("dt_loading_telemetry", "sensor_fault_flag")
