"""
Bound agent tools (spec §5.3). Every tool is a plain async function over the shared DB pool /
external APIs; nodes may only reason over what these tools return.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import orjson
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.modules.knowledge.sop_store import (
    get_safety_lockout_chunks,
    search_sop_manuals,
)

logger = logging.getLogger(__name__)
settings = get_settings()

THUNDERSTORM_CODES = {95, 96, 99}
HEAVY_RAIN_MM_PER_H = 4.0
GUST_LIMIT_KMH = 50.0
IST = timedelta(hours=5, minutes=30)
WORK_WINDOW_HOURS = 4


# ------------------------------------------------------------------ diagnostic tools


async def get_dt_risk_and_shap(db: AsyncSession, dt_id: str) -> dict[str, Any] | None:
    row = (
        await db.execute(
            text(
                """
                SELECT dt.dt_id::text AS dt_id, dt.dt_code, dt.rated_kva, dt.lat, dt.lon, dt.install_date,
                       dt.status AS dt_status, f.subdivision_code, f.feeder_code,
                       rp.prediction_id::text AS prediction_id, rp.risk_score, rp.risk_tier, rp.prob_30d, rp.prob_90d,
                       rp.estimated_days_to_failure, rp.hazard_ratio, rp.anomaly_flag, rp.anomaly_score,
                       rp.shap_drivers, rp.model_version, rp.scored_at
                FROM distribution_transformers dt
                JOIN feeders f ON f.feeder_id = dt.feeder_id
                LEFT JOIN risk_predictions rp ON rp.dt_id = dt.dt_id AND rp.is_latest = TRUE
                WHERE dt.dt_id = CAST(:dt_id AS uuid)
                """
            ),
            {"dt_id": dt_id},
        )
    ).mappings().first()
    return dict(row) if row else None


async def get_recent_nlp_notes(db: AsyncSession, dt_id: str, limit: int = 8) -> list[dict[str, Any]]:
    rows = (
        await db.execute(
            text(
                """
                SELECT ml.logged_at, ml.raw_work_note, ps.fault_category, ps.nlp_severity_score,
                       ps.detected_entities, ps.repeat_symptom_count_30d
                FROM maintenance_logs ml
                JOIN parsed_maintenance_signals ps ON ps.log_id = ml.log_id
                WHERE ml.dt_id = CAST(:dt_id AS uuid)
                ORDER BY ml.logged_at DESC
                LIMIT :lim
                """
            ),
            {"dt_id": dt_id, "lim": limit},
        )
    ).mappings().all()
    return [
        {
            "logged_at": r["logged_at"].isoformat(),
            "note": r["raw_work_note"][:240],
            "fault_category": r["fault_category"],
            "severity": round(float(r["nlp_severity_score"]), 2),
            "entities": list(r["detected_entities"] or []),
            "repeat_count_30d": int(r["repeat_symptom_count_30d"] or 0),
        }
        for r in rows
    ]


async def has_active_work_order(db: AsyncSession, dt_id: str) -> str | None:
    return (
        await db.execute(
            text(
                "SELECT order_id::text FROM dispatch_work_orders WHERE dt_id = CAST(:d AS uuid) "
                "AND status IN ('OPEN', 'DISPATCHED', 'IN_PROGRESS') LIMIT 1"
            ),
            {"d": dt_id},
        )
    ).scalar()


# ------------------------------------------------------------------ SOP RAG tool


async def search_sop_manuals_pgvector(db: AsyncSession, fault_type: str, kva_rating: int) -> dict[str, list[dict[str, Any]]]:
    fault_chunks = await search_sop_manuals(db, fault_type, kva_rating, k=4)
    safety = await get_safety_lockout_chunks(db, kva_rating)
    return {"fault_chunks": fault_chunks, "safety_chunks": safety}


# ------------------------------------------------------------------ dispatch coordination tools


async def get_open_meteo_forecast(lat: float, lon: float) -> dict[str, Any]:
    """72-hour Open-Meteo forecast (free, no key) with thunderstorm/heavy-rain/wind hazard windows."""
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_gusts_10m",
        "forecast_days": 3,
        "timezone": "UTC",
    }
    try:
        async with httpx.AsyncClient(timeout=settings.WEATHER_TIMEOUT_SECONDS) as client:
            resp = await client.get(settings.OPEN_METEO_FORECAST_URL, params=params)
            resp.raise_for_status()
            hourly = resp.json()["hourly"]
    except Exception as exc:
        logger.warning("Open-Meteo forecast unavailable: %s", exc)
        return {"available": False, "error": str(exc)}
    return assess_weather_hazards(hourly, now=datetime.now(UTC))


def assess_weather_hazards(hourly: dict[str, list[Any]], now: datetime) -> dict[str, Any]:
    hours = []
    for i, t in enumerate(hourly["time"]):
        ts = datetime.fromisoformat(t).replace(tzinfo=UTC)
        code = int(hourly["weather_code"][i] or 0)
        rain = float(hourly["precipitation"][i] or 0.0)
        gust = float(hourly["wind_gusts_10m"][i] or 0.0)
        reasons = []
        if code in THUNDERSTORM_CODES:
            reasons.append("thunderstorm")
        if rain >= HEAVY_RAIN_MM_PER_H:
            reasons.append(f"heavy rain {rain:.1f} mm/h")
        if gust >= GUST_LIMIT_KMH:
            reasons.append(f"wind gusts {gust:.0f} km/h")
        hours.append({"ts": ts, "code": code, "rain": rain, "gust": gust, "temp": hourly["temperature_2m"][i], "hazards": reasons})

    hazard_windows = [
        {"start_utc": h["ts"].isoformat(), "hazards": h["hazards"]} for h in hours if h["hazards"] and h["ts"] >= now
    ]
    safe_window = None
    earliest = now + timedelta(hours=2)
    for i in range(len(hours) - WORK_WINDOW_HOURS):
        block = hours[i : i + WORK_WINDOW_HOURS]
        start_local = block[0]["ts"] + IST
        end_local = block[-1]["ts"] + IST + timedelta(hours=1)
        if block[0]["ts"] < earliest or not (8 <= start_local.hour and end_local.hour <= 17 and end_local.date() == start_local.date()):
            continue
        neighbours = hours[max(i - 1, 0) : i + WORK_WINDOW_HOURS + 1]
        if any(h["hazards"] for h in neighbours):
            continue
        safe_window = {
            "start_utc": block[0]["ts"].isoformat(),
            "end_utc": (block[-1]["ts"] + timedelta(hours=1)).isoformat(),
            "start_ist": start_local.strftime("%Y-%m-%d %H:%M IST"),
            "end_ist": end_local.strftime("%H:%M IST"),
            "max_temp_c": max(float(h["temp"] or 0) for h in block),
        }
        break
    return {
        "available": True,
        "hazard_hours_72h": len(hazard_windows),
        "hazard_windows": hazard_windows[:12],
        "thunderstorm_forecast": any("thunderstorm" in h["hazards"] for h in hours if h["ts"] >= now),
        "recommended_window": safe_window,
    }


def weather_window_status(weather: dict[str, Any]) -> str:
    if not weather.get("available"):
        return "FORECAST_UNAVAILABLE: confirm local weather before outage; SOP-WX-07 stop-work rules apply"
    win = weather.get("recommended_window")
    hazards = weather.get("hazard_hours_72h", 0)
    if win is None:
        return f"NO_SAFE_WINDOW_72H: {hazards} hazard hour(s) forecast; reschedule beyond 72h per SOP-WX-07"
    prefix = "SAFE_WINDOW" if hazards == 0 else f"SAFE_WINDOW_AFTER_HAZARD ({hazards} hazard hour(s) flagged)"
    return f"{prefix}: {win['start_ist']} to {win['end_ist']}"


async def get_available_crews(db: AsyncSession, subdivision_id: str, lat: float, lon: float) -> list[dict[str, Any]]:
    rows = (
        await db.execute(
            text(
                """
                SELECT c.crew_id::text AS crew_id, c.crew_code, c.lead_name, c.phone, c.is_available,
                       c.active_order_count, c.preferred_lang,
                       ROUND((ST_Distance(
                           COALESCE(c.current_point, s.depot_point),
                           ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography) / 1000.0)::numeric, 2)::float AS distance_km
                FROM crews c
                JOIN subdivisions s ON s.subdivision_code = c.subdivision_code
                WHERE c.subdivision_code = :sub
                ORDER BY c.is_available DESC, c.active_order_count ASC, distance_km ASC NULLS LAST
                """
            ),
            {"sub": subdivision_id, "lat": lat, "lon": lon},
        )
    ).mappings().all()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ closed-loop tool


async def save_ground_truth_label(
    db: AsyncSession,
    dt_id: str,
    ticket_id: str | None,
    label: int,
    *,
    fault_type: str | None,
    notes: str | None,
    verified_by: str,
) -> str:
    """Writes 1 = confirmed fault / 0 = false alarm to dt_fault_history with the model's feature snapshot."""
    snap = (
        await db.execute(
            text(
                """
                SELECT rp.prediction_id::text AS prediction_id, rp.feature_snapshot, rp.model_version
                FROM risk_predictions rp
                WHERE rp.prediction_id = COALESCE(
                    (SELECT prediction_id FROM dispatch_work_orders WHERE order_id = CAST(:t AS uuid)),
                    (SELECT prediction_id FROM risk_predictions WHERE dt_id = CAST(:d AS uuid) AND is_latest = TRUE LIMIT 1))
                """
            ),
            {"t": ticket_id, "d": dt_id},
        )
    ).mappings().first()
    label_id = (
        await db.execute(
            text(
                """
                INSERT INTO dt_fault_history (dt_id, work_order_id, prediction_id, label, fault_type, source,
                                              verified_by, notes, feature_snapshot, model_version)
                VALUES (CAST(:d AS uuid), CAST(:t AS uuid), CAST(:p AS uuid), :label, :ft, 'FIELD_VERIFICATION',
                        :by, :notes, CAST(:snap AS jsonb), :mv)
                ON CONFLICT (work_order_id) WHERE work_order_id IS NOT NULL DO NOTHING
                RETURNING label_id::text
                """
            ),
            {
                "d": dt_id,
                "t": ticket_id,
                "p": snap["prediction_id"] if snap else None,
                "label": int(label),
                "ft": fault_type,
                "by": verified_by,
                "notes": notes,
                "snap": orjson.dumps((snap or {}).get("feature_snapshot") or {}).decode(),
                "mv": snap["model_version"] if snap else None,
            },
        )
    ).scalar()
    if label_id is None and ticket_id:
        label_id = (
            await db.execute(
                text("SELECT label_id::text FROM dt_fault_history WHERE work_order_id = CAST(:t AS uuid)"), {"t": ticket_id}
            )
        ).scalar()
    return str(label_id)


# ------------------------------------------------------------------ audit + workflow registry


async def audit(
    db: AsyncSession,
    *,
    thread_id: str,
    dt_id: str | None,
    node: str,
    event_type: str,
    actor: str,
    payload: dict[str, Any] | None = None,
) -> None:
    await db.execute(
        text(
            """
            INSERT INTO agent_audit_logs (thread_id, dt_id, node, event_type, actor, payload)
            VALUES (:th, CAST(:dt AS uuid), :node, :ev, :actor, CAST(:payload AS jsonb))
            """
        ),
        {
            "th": thread_id,
            "dt": dt_id,
            "node": node,
            "ev": event_type,
            "actor": actor,
            "payload": orjson.dumps(payload or {}, default=str).decode(),
        },
    )


async def set_workflow_status(db: AsyncSession, thread_id: str, status: str, **fields: Any) -> None:
    sets = ["status = :status", "updated_at = now()"]
    params: dict[str, Any] = {"th": thread_id, "status": status}
    for key in ("work_order_id", "sde_decision", "reviewer_id"):
        if key in fields:
            sets.append(f"{key} = :{key}" if key != "work_order_id" else "work_order_id = CAST(:work_order_id AS uuid)")
            params[key] = fields[key]
    if "summary" in fields:
        sets.append("summary = summary || CAST(:summary AS jsonb)")
        params["summary"] = orjson.dumps(fields["summary"], default=str).decode()
    await db.execute(text(f"UPDATE agent_workflows SET {', '.join(sets)} WHERE thread_id = :th"), params)


def new_thread_id() -> str:
    return f"triage-{uuid.uuid4().hex[:20]}"
