from datetime import UTC, datetime
import time
from typing import Any
import uuid

from fastapi import HTTPException, status
import orjson
from sqlalchemy import desc, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.dsa.priority_ranker import DispatchPriorityRanker
from app.core.dsa.rate_limiter import TokenBucketRateLimiter
from app.core.dsa.sliding_window import EWMAThermalCoupler, RapidOilDropDetector
from app.db.models import DistributionTransformer, DtLoadingTelemetry, Feeder, IoTAlertEvent
from app.db.redis_client import redis_manager
from app.modules.auth.service import AuditService, AuthService
from app.modules.ingestion.adapters import Esp32PacketAdapter
from app.modules.iot.schemas import IoTTelemetryPayload

settings = get_settings()


class IoTTelemetryService:
    OIL_WINDOW_PREFIX = "phasor:iot:oilwin:"

    @classmethod
    async def _check_rapid_oil_drop(
        cls, r: Any, dt_id: str, now_epoch: float, oil_level_pct: float | None
    ) -> tuple[bool, float]:
        """60-second sliding-window check in Redis + RapidOilDropDetector (>10% drop = oil theft/rupture)."""
        if oil_level_pct is None:
            return False, 0.0
        wkey = f"{cls.OIL_WINDOW_PREFIX}{dt_id}"
        cutoff = now_epoch - 60.0
        raw_hist = await r.lrange(wkey, 0, 30)
        detector = RapidOilDropDetector(window_seconds=60, drop_threshold_pct=10.0)
        samples: list[tuple[float, float]] = []
        for entry in raw_hist:
            try:
                ts_e, lvl = orjson.loads(entry)
                if float(ts_e) >= cutoff:
                    samples.append((float(ts_e), float(lvl)))
            except Exception:
                continue
        samples.sort(key=lambda x: x[0])
        for ts_e, lvl in samples:
            detector.push(ts_e, lvl)
        rapid_drop, drop_pct = detector.push(now_epoch, oil_level_pct)

        pipe = r.pipeline(transaction=True)
        pipe.lpush(wkey, orjson.dumps([now_epoch, oil_level_pct]).decode("utf-8"))
        pipe.ltrim(wkey, 0, 29)
        pipe.expire(wkey, 120)
        await pipe.execute()
        return rapid_drop, drop_pct

    @classmethod
    async def ingest_telemetry(
        cls,
        db: AsyncSession,
        payload: IoTTelemetryPayload,
        authorization: str | None = None,
    ) -> dict[str, Any]:
        # Split Auth M2M enforcement: a device token scoped to this node is mandatory.
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing IoT device Bearer token")
        token = authorization.split(" ", 1)[1].strip()
        AuthService.verify_iot_device_token(token, payload.iot_node_id)

        # Redis Lua Token Bucket Rate Limiter (protects against boot-looping ESP32s)
        allowed, remaining = await TokenBucketRateLimiter.consume(
            f"iot:{payload.iot_node_id}",
            capacity=max(20, settings.IOT_RATE_LIMIT_PER_MIN),
            refill_per_sec=max(2.0, settings.IOT_RATE_LIMIT_PER_MIN / 60.0),
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="IoT node exceeded Token Bucket rate limit",
            )

        row = (
            await db.execute(
                select(DistributionTransformer, Feeder.subdivision_code)
                .join(Feeder, Feeder.feeder_id == DistributionTransformer.feeder_id)
                .where(DistributionTransformer.iot_node_id == payload.iot_node_id)
            )
        ).first()
        if row is None:
            raise HTTPException(
                status_code=404, detail=f"No transformer paired with iot_node_id '{payload.iot_node_id}'"
            )

        dt_obj, subdivision_code = row
        pkt = payload.model_dump()
        pkt["dt_code"] = dt_obj.dt_code
        canonical = Esp32PacketAdapter().adapt(pkt)
        now_ts = canonical.ts
        load_pct, unbalance, sensor_fault, fault_reason = canonical.check_physical_bounds(dt_obj.rated_kva)

        # Quarantine faulty physical readings (e.g. DS18B20 -127C disconnect, >250% load)
        if sensor_fault:
            stmt_fault = pg_insert(DtLoadingTelemetry).values(
                dt_id=dt_obj.dt_id,
                ts=now_ts,
                source="IOT_HTTP",
                load_kva=canonical.load_kva,
                load_pct=load_pct,
                i_r=canonical.i_r,
                i_y=canonical.i_y,
                i_b=canonical.i_b,
                i_neutral=canonical.i_neutral,
                v_ln_avg=canonical.v_ln_avg,
                phase_unbalance_pct=unbalance,
                oil_temp_c=canonical.oil_temp_c,
                ambient_temp_c=canonical.ambient_temp_c,
                oil_level_pct=canonical.oil_level_pct,
                vibration_rms=canonical.vibration_rms,
                is_anomaly=False,
                sensor_fault_flag=True,
                sensor_fault_reason=fault_reason,
            ).on_conflict_do_update(
                index_elements=["dt_id", "ts"],
                set_={
                    "sensor_fault_flag": True,
                    "sensor_fault_reason": fault_reason,
                    "is_anomaly": False,
                },
            )
            await db.execute(stmt_fault)
            dt_obj.iot_last_seen_at = now_ts
            await db.commit()
            await redis_manager.record_iot_heartbeat(str(dt_obj.dt_id), now_ts.timestamp())
            return {
                "status": "quarantined_sensor_fault",
                "dt_id": str(dt_obj.dt_id),
                "dt_code": dt_obj.dt_code,
                "load_pct": load_pct,
                "phase_unbalance_pct": unbalance,
                "sensor_fault_flag": True,
                "sensor_fault_reason": fault_reason,
                "breach_triggered": False,
                "promoted_rank_1": False,
                "rate_limit_remaining": remaining,
            }

        coupler = EWMAThermalCoupler()
        therm = coupler.update(
            load_pct=load_pct,
            oil_temp_c=canonical.oil_temp_c,
            ambient_temp_c=canonical.ambient_temp_c or 34.0,
        )

        r = await redis_manager.connect()
        rapid_oil_drop, oil_drop_pct = await cls._check_rapid_oil_drop(
            r, str(dt_obj.dt_id), now_ts.timestamp(), canonical.oil_level_pct
        )

        hyst_key = f"{redis_manager.IOT_HYSTERESIS_PREFIX}{dt_obj.dt_id}"
        is_severe_breach = (
            load_pct >= 105.0
            or (canonical.oil_temp_c is not None and canonical.oil_temp_c >= 82.0)
            or (canonical.oil_level_pct is not None and canonical.oil_level_pct <= 60.0)
            or rapid_oil_drop
            or unbalance >= 28.0
            or bool(therm["is_thermal_anomaly"])
        )
        is_elevated = load_pct >= 92.0 or (canonical.oil_temp_c is not None and canonical.oil_temp_c >= 75.0)

        breach_triggered = False
        if is_severe_breach:
            await r.set(hyst_key, 3, ex=180)
            breach_triggered = True
        elif is_elevated:
            streak = await r.incr(hyst_key)
            await r.expire(hyst_key, 180)
            if streak >= 2:
                breach_triggered = True
        else:
            await r.delete(hyst_key)

        stmt = pg_insert(DtLoadingTelemetry).values(
            dt_id=dt_obj.dt_id,
            ts=now_ts,
            source="IOT_HTTP",
            load_kva=canonical.load_kva,
            load_pct=load_pct,
            i_r=canonical.i_r,
            i_y=canonical.i_y,
            i_b=canonical.i_b,
            i_neutral=canonical.i_neutral,
            v_ln_avg=canonical.v_ln_avg,
            phase_unbalance_pct=unbalance,
            oil_temp_c=canonical.oil_temp_c,
            ambient_temp_c=canonical.ambient_temp_c,
            oil_level_pct=canonical.oil_level_pct,
            vibration_rms=canonical.vibration_rms,
            is_anomaly=breach_triggered,
            anomaly_score=therm.get("thermal_decoupling_c"),
            sensor_fault_flag=False,
            sensor_fault_reason=None,
        ).on_conflict_do_update(
            index_elements=["dt_id", "ts"],
            set_={
                "load_kva": canonical.load_kva,
                "load_pct": load_pct,
                "i_r": canonical.i_r,
                "i_y": canonical.i_y,
                "i_b": canonical.i_b,
                "phase_unbalance_pct": unbalance,
                "oil_temp_c": canonical.oil_temp_c,
                "oil_level_pct": canonical.oil_level_pct,
                "is_anomaly": breach_triggered,
                "sensor_fault_flag": False,
                "sensor_fault_reason": None,
            },
        )
        await db.execute(stmt)
        dt_obj.iot_last_seen_at = now_ts

        promoted_rank_1 = False
        if breach_triggered:
            boosted_prob = max(0.95, min(0.99, 0.85 + max(0.0, load_pct - 90.0) * 0.004))
            boosted_score = DispatchPriorityRanker.compute_composite_score(
                prob_30d=boosted_prob,
                est_avoided_cost_inr=float(dt_obj.replacement_cost_inr),
                criticality_weight=float(dt_obj.criticality_weight),
                iot_breach_boost=1500.0,
            )
            await db.execute(
                text(
                    """
                    UPDATE risk_predictions
                    SET prob_30d = GREATEST(prob_30d, :prob),
                        risk_band = 'CRITICAL',
                        composite_priority_score = GREATEST(composite_priority_score, :cscore),
                        trigger_source = 'IOT_ALERT',
                        scored_at = :now_ts
                    WHERE dt_id = :dt_id AND is_latest = TRUE
                    """
                ),
                {
                    "prob": round(boosted_prob, 4),
                    "cscore": boosted_score,
                    "now_ts": now_ts,
                    "dt_id": dt_obj.dt_id,
                },
            )
            alert_type = (
                "RAPID_OIL_THEFT_OR_RUPTURE"
                if rapid_oil_drop
                else ("THERMAL_OVERLOAD_BREACH" if load_pct >= 100 else "OIL_THERMAL_ANOMALY")
            )
            db.add(
                IoTAlertEvent(
                    dt_id=dt_obj.dt_id,
                    iot_node_id=payload.iot_node_id,
                    alert_type=alert_type,
                    severity="CRITICAL",
                    trigger_metrics={
                        "load_pct": load_pct,
                        "oil_temp_c": canonical.oil_temp_c,
                        "oil_level_pct": canonical.oil_level_pct,
                        "rapid_oil_drop_pct_60s": oil_drop_pct,
                        "phase_unbalance_pct": unbalance,
                        "thermal_decoupling_c": therm.get("thermal_decoupling_c"),
                    },
                )
            )
            await redis_manager.promote_dt_in_queue(
                subdivision_code=subdivision_code,
                dt_id=str(dt_obj.dt_id),
                boosted_score=boosted_score,
                updated_fields={
                    "prob_30d": round(boosted_prob, 4),
                    "risk_band": "CRITICAL",
                    "latest_load_pct": load_pct,
                    "phase_unbalance_pct": unbalance,
                    "iot_live": True,
                    "iot_status_label": "LIVE BREACH · Auto-Promoted",
                },
            )
            promoted_rank_1 = True

        await db.commit()
        await redis_manager.record_iot_heartbeat(str(dt_obj.dt_id), now_ts.timestamp())

        ws_event = {
            "event": "iot_telemetry",
            "dt_id": str(dt_obj.dt_id),
            "dt_code": dt_obj.dt_code,
            "iot_node_id": payload.iot_node_id,
            "ts": now_ts.isoformat(),
            "load_kva": canonical.load_kva,
            "load_pct": load_pct,
            "i_r": canonical.i_r,
            "i_y": canonical.i_y,
            "i_b": canonical.i_b,
            "phase_unbalance_pct": unbalance,
            "oil_temp_c": canonical.oil_temp_c,
            "oil_level_pct": canonical.oil_level_pct,
            "rapid_oil_drop_pct_60s": oil_drop_pct,
            "vibration_rms": canonical.vibration_rms,
            "sensor_fault_flag": False,
            "breach_triggered": breach_triggered,
            "promoted_rank_1": promoted_rank_1,
        }
        await redis_manager.publish_telemetry_event(subdivision_code, ws_event)

        return {
            "status": "accepted",
            "dt_id": str(dt_obj.dt_id),
            "dt_code": dt_obj.dt_code,
            "load_pct": load_pct,
            "phase_unbalance_pct": unbalance,
            "rapid_oil_drop_60s": rapid_oil_drop,
            "sensor_fault_flag": False,
            "breach_triggered": breach_triggered,
            "promoted_rank_1": promoted_rank_1,
            "rate_limit_remaining": remaining,
        }

    @staticmethod
    async def list_iot_nodes(db: AsyncSession, subdivision_code: str | None = None) -> list[dict[str, Any]]:
        sql = text(
            """
            SELECT
                dt.dt_id, dt.dt_code, dt.iot_node_id, dt.rated_kva, dt.iot_last_seen_at,
                f.subdivision_code, f.feeder_code,
                rp.prob_30d, rp.risk_band,
                t.load_pct, t.i_r, t.i_y, t.i_b, t.phase_unbalance_pct,
                t.oil_temp_c, t.oil_level_pct, t.vibration_rms, t.ts AS last_reading_ts,
                (SELECT COUNT(*) FROM iot_alert_events ia WHERE ia.dt_id = dt.dt_id AND ia.acknowledged = FALSE) AS unack_alerts
            FROM distribution_transformers dt
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
            LEFT JOIN LATERAL (
                SELECT load_pct, i_r, i_y, i_b, phase_unbalance_pct, oil_temp_c, oil_level_pct, vibration_rms, ts
                FROM dt_loading_telemetry
                WHERE dt_id = dt.dt_id AND sensor_fault_flag = FALSE
                ORDER BY ts DESC
                LIMIT 1
            ) t ON TRUE
            WHERE dt.iot_node_id IS NOT NULL
              AND (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
            ORDER BY rp.prob_30d DESC NULLS LAST, dt.dt_code ASC
            """
        )
        rows = (await db.execute(sql, {"subdiv": subdivision_code})).mappings().all()
        now_epoch = time.time()
        out = []
        for r in rows:
            item = dict(r)
            hb = await redis_manager.get_iot_last_seen(str(item["dt_id"]))
            last_epoch = hb or (item["iot_last_seen_at"].timestamp() if item["iot_last_seen_at"] else None)
            if last_epoch is None:
                item["iot_live"] = False
                item["heartbeat_label"] = "Registered · Using CSV baseline"
            else:
                age_sec = max(0, int(now_epoch - last_epoch))
                item["iot_live"] = age_sec <= settings.IOT_OFFLINE_THRESHOLD_SECONDS
                item["heartbeat_label"] = (
                    f"Live ESP32 · {age_sec}s ago"
                    if item["iot_live"]
                    else f"Last seen {max(1, age_sec // 60)}m ago · Using CSV baseline"
                )
            out.append(item)
        return out

    @staticmethod
    async def get_stream_history(db: AsyncSession, dt_id: uuid.UUID, limit: int = 60) -> list[dict[str, Any]]:
        rows = (
            await db.execute(
                select(DtLoadingTelemetry)
                .where(DtLoadingTelemetry.dt_id == dt_id, DtLoadingTelemetry.sensor_fault_flag.is_(False))
                .order_by(desc(DtLoadingTelemetry.ts))
                .limit(limit)
            )
        ).scalars().all()
        rows_asc = list(reversed(rows))
        return [
            {
                "ts": r.ts,
                "source": r.source,
                "load_kva": r.load_kva,
                "load_pct": r.load_pct,
                "i_r": r.i_r,
                "i_y": r.i_y,
                "i_b": r.i_b,
                "phase_unbalance_pct": r.phase_unbalance_pct,
                "oil_temp_c": r.oil_temp_c,
                "oil_level_pct": r.oil_level_pct,
                "vibration_rms": r.vibration_rms,
                "is_anomaly": r.is_anomaly,
                "sensor_fault_flag": r.sensor_fault_flag,
            }
            for r in rows_asc
        ]

    @staticmethod
    async def list_alerts(db: AsyncSession, unacknowledged_only: bool = True) -> list[dict[str, Any]]:
        stmt = select(IoTAlertEvent).order_by(desc(IoTAlertEvent.created_at)).limit(50)
        if unacknowledged_only:
            stmt = stmt.where(IoTAlertEvent.acknowledged.is_(False))
        rows = (await db.execute(stmt)).scalars().all()
        return [
            {
                "alert_id": a.alert_id,
                "dt_id": a.dt_id,
                "iot_node_id": a.iot_node_id,
                "alert_type": a.alert_type,
                "severity": a.severity,
                "trigger_metrics": a.trigger_metrics,
                "acknowledged": a.acknowledged,
                "created_at": a.created_at,
            }
            for a in rows
        ]

    @staticmethod
    async def acknowledge_alert(db: AsyncSession, alert_id: uuid.UUID, actor: str = "AE-BBSR-East") -> dict[str, Any]:
        alert = (
            await db.execute(select(IoTAlertEvent).where(IoTAlertEvent.alert_id == alert_id))
        ).scalar_one_or_none()
        if alert is None:
            raise HTTPException(status_code=404, detail="IoT alert not found")
        alert.acknowledged = True
        alert.acknowledged_by = actor
        alert.acknowledged_at = datetime.now(UTC)
        await AuditService.record(
            db,
            actor=actor,
            action="ACK_IOT_ALERT",
            entity_type="iot_alert",
            entity_id=str(alert_id),
            details={"iot_node_id": alert.iot_node_id},
        )
        await db.commit()
        return {"alert_id": alert.alert_id, "acknowledged": True, "acknowledged_at": alert.acknowledged_at}
