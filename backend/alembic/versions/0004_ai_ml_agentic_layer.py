"""AI/ML/agentic layer: parsed NLP signals, risk snapshot fields, weather, pgvector SOPs,
ground-truth fault history, LangGraph workflow registry and immutable agent audit trail."""

from alembic import op

revision = "0004_ai_ml_agentic_layer"
down_revision = "0003_iot_m2m_sensor_fault"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS parsed_maintenance_signals (
            signal_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            log_id UUID NOT NULL UNIQUE REFERENCES maintenance_logs(log_id) ON DELETE CASCADE,
            dt_id UUID NOT NULL REFERENCES distribution_transformers(dt_id) ON DELETE CASCADE,
            reported_at TIMESTAMPTZ NOT NULL,
            detected_entities TEXT[] NOT NULL DEFAULT '{}',
            fault_category VARCHAR(24) NOT NULL,
            nlp_severity_score DOUBLE PRECISION NOT NULL,
            repeat_symptom_count_30d INTEGER NOT NULL DEFAULT 0,
            in_text_repeat_hint INTEGER NOT NULL DEFAULT 0,
            semantic_category VARCHAR(24),
            semantic_confidence DOUBLE PRECISION,
            parse_stage VARCHAR(12) NOT NULL DEFAULT 'rule',
            entity_spans JSONB NOT NULL DEFAULT '[]'::jsonb,
            parser_version VARCHAR(24) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_pms_category CHECK (fault_category IN
                ('OIL_LEAK','BUSHING_FAULT','THERMAL_OVERLOAD','INSULATION_STRESS','FUSE_TRIP','ROUTINE_OK')),
            CONSTRAINT ck_pms_severity CHECK (nlp_severity_score BETWEEN 0 AND 1)
        );
        CREATE INDEX IF NOT EXISTS idx_pms_dt_reported ON parsed_maintenance_signals (dt_id, reported_at DESC);
        """
    )

    op.execute(
        """
        ALTER TABLE risk_predictions
            ADD COLUMN IF NOT EXISTS risk_score DOUBLE PRECISION,
            ADD COLUMN IF NOT EXISTS risk_tier VARCHAR(12),
            ADD COLUMN IF NOT EXISTS hazard_ratio DOUBLE PRECISION,
            ADD COLUMN IF NOT EXISTS estimated_days_to_failure INTEGER,
            ADD COLUMN IF NOT EXISTS anomaly_flag BOOLEAN NOT NULL DEFAULT FALSE,
            ADD COLUMN IF NOT EXISTS anomaly_score DOUBLE PRECISION;
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS weather_readings (
            location_key VARCHAR(40) NOT NULL,
            ts TIMESTAMPTZ NOT NULL,
            latitude DOUBLE PRECISION NOT NULL,
            longitude DOUBLE PRECISION NOT NULL,
            temperature_c DOUBLE PRECISION,
            humidity_pct DOUBLE PRECISION,
            rain_mm DOUBLE PRECISION,
            apparent_temp_c DOUBLE PRECISION,
            source VARCHAR(24) NOT NULL DEFAULT 'OPEN_METEO',
            PRIMARY KEY (location_key, ts)
        );
        SELECT create_hypertable('weather_readings', 'ts',
            chunk_time_interval => INTERVAL '30 days', if_not_exists => TRUE, migrate_data => TRUE);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS sop_documents (
            chunk_id VARCHAR(80) PRIMARY KEY,
            doc_id VARCHAR(64) NOT NULL,
            doc_title VARCHAR(200) NOT NULL,
            section VARCHAR(200) NOT NULL,
            source_authority TEXT NOT NULL,
            fault_tags TEXT[] NOT NULL DEFAULT '{}',
            kva_min INTEGER NOT NULL DEFAULT 0,
            kva_max INTEGER NOT NULL DEFAULT 100000,
            content TEXT NOT NULL,
            steps JSONB NOT NULL DEFAULT '[]'::jsonb,
            spares TEXT[] NOT NULL DEFAULT '{}',
            is_safety_lockout BOOLEAN NOT NULL DEFAULT FALSE,
            content_hash VARCHAR(64) NOT NULL,
            embed_model VARCHAR(80) NOT NULL,
            embedding vector(384) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_sop_embedding_hnsw ON sop_documents
            USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX IF NOT EXISTS idx_sop_fault_tags ON sop_documents USING gin (fault_tags);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS dt_fault_history (
            label_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            dt_id UUID NOT NULL REFERENCES distribution_transformers(dt_id) ON DELETE CASCADE,
            work_order_id UUID REFERENCES dispatch_work_orders(order_id) ON DELETE SET NULL,
            prediction_id UUID REFERENCES risk_predictions(prediction_id) ON DELETE SET NULL,
            label SMALLINT NOT NULL,
            fault_type VARCHAR(40),
            source VARCHAR(24) NOT NULL DEFAULT 'FIELD_VERIFICATION',
            verified_by VARCHAR(80),
            notes TEXT,
            feature_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
            model_version VARCHAR(40),
            consumed_by_model_version VARCHAR(40),
            verified_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_dfh_label CHECK (label IN (0, 1)),
            CONSTRAINT ck_dfh_source CHECK (source IN ('FIELD_VERIFICATION', 'HISTORICAL', 'PUBLIC_DATASET'))
        );
        CREATE UNIQUE INDEX IF NOT EXISTS uq_dfh_work_order ON dt_fault_history (work_order_id)
            WHERE work_order_id IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_dfh_dt_verified ON dt_fault_history (dt_id, verified_at DESC);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_workflows (
            thread_id VARCHAR(64) PRIMARY KEY,
            dt_id UUID NOT NULL REFERENCES distribution_transformers(dt_id) ON DELETE CASCADE,
            status VARCHAR(32) NOT NULL,
            trigger_source VARCHAR(32) NOT NULL DEFAULT 'SDE_MANUAL',
            risk_score DOUBLE PRECISION,
            work_order_id UUID REFERENCES dispatch_work_orders(order_id) ON DELETE SET NULL,
            sde_decision VARCHAR(12),
            reviewer_id VARCHAR(80),
            summary JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_aw_status CHECK (status IN
                ('RUNNING','AWAITING_SDE_APPROVAL','REJECTED','DISPATCHED','CLOSED','FAILED'))
        );
        CREATE INDEX IF NOT EXISTS idx_aw_dt_created ON agent_workflows (dt_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_aw_work_order ON agent_workflows (work_order_id);
        CREATE UNIQUE INDEX IF NOT EXISTS uq_aw_one_open_per_dt ON agent_workflows (dt_id)
            WHERE status IN ('RUNNING', 'AWAITING_SDE_APPROVAL');
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_audit_logs (
            audit_id BIGSERIAL PRIMARY KEY,
            thread_id VARCHAR(64) NOT NULL,
            dt_id UUID,
            node VARCHAR(48) NOT NULL,
            event_type VARCHAR(48) NOT NULL,
            actor VARCHAR(80) NOT NULL,
            payload JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE INDEX IF NOT EXISTS idx_aal_thread ON agent_audit_logs (thread_id, audit_id);

        CREATE OR REPLACE FUNCTION phasor_block_audit_mutation() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'agent_audit_logs is append-only (attempted %)', TG_OP;
        END;
        $$ LANGUAGE plpgsql;

        DROP TRIGGER IF EXISTS trg_agent_audit_immutable ON agent_audit_logs;
        CREATE TRIGGER trg_agent_audit_immutable
            BEFORE UPDATE OR DELETE ON agent_audit_logs
            FOR EACH ROW EXECUTE FUNCTION phasor_block_audit_mutation();
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS agent_audit_logs;")
    op.execute("DROP FUNCTION IF EXISTS phasor_block_audit_mutation();")
    op.execute("DROP TABLE IF EXISTS agent_workflows;")
    op.execute("DROP TABLE IF EXISTS dt_fault_history;")
    op.execute("DROP TABLE IF EXISTS sop_documents;")
    op.execute("DROP TABLE IF EXISTS weather_readings;")
    op.execute(
        """
        ALTER TABLE risk_predictions
            DROP COLUMN IF EXISTS anomaly_score,
            DROP COLUMN IF EXISTS anomaly_flag,
            DROP COLUMN IF EXISTS estimated_days_to_failure,
            DROP COLUMN IF EXISTS hazard_ratio,
            DROP COLUMN IF EXISTS risk_tier,
            DROP COLUMN IF EXISTS risk_score;
        """
    )
    op.execute("DROP TABLE IF EXISTS parsed_maintenance_signals;")
