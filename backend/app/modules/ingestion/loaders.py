"""
1-click AI data loaders + bootstrap (spec §3, §7 Phase 1–4).

    python -m app.modules.ingestion.loaders      # weather -> SOP index -> NLP parse -> train -> score

Every step is idempotent: re-running produces identical row counts.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings, resolve_path

logger = logging.getLogger(__name__)
settings = get_settings()

BHUBANESWAR = {"location_key": "BHUBANESWAR", "lat": 20.2812, "lon": 85.8434}
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _upsert_weather(sync_db: Session, df: pd.DataFrame, loc: dict[str, Any], source: str) -> int:
    before = sync_db.execute(text("SELECT COUNT(*) FROM weather_readings WHERE location_key = :k"), {"k": loc["location_key"]}).scalar()
    rows = [
        {
            "k": loc["location_key"],
            "ts": r.ts.to_pydatetime(),
            "lat": loc["lat"],
            "lon": loc["lon"],
            "t": None if pd.isna(r.temperature_c) else float(r.temperature_c),
            "h": None if pd.isna(r.humidity_pct) else float(r.humidity_pct),
            "rain": None if pd.isna(r.rain_mm) else float(r.rain_mm),
            "app": None if pd.isna(r.apparent_temp_c) else float(r.apparent_temp_c),
            "src": source,
        }
        for r in df.itertuples()
    ]
    for i in range(0, len(rows), 2000):
        sync_db.execute(
            text(
                """
                INSERT INTO weather_readings (location_key, ts, latitude, longitude, temperature_c, humidity_pct,
                                              rain_mm, apparent_temp_c, source)
                VALUES (:k, :ts, :lat, :lon, :t, :h, :rain, :app, :src)
                ON CONFLICT (location_key, ts) DO NOTHING
                """
            ),
            rows[i : i + 2000],
        )
    sync_db.commit()
    after = sync_db.execute(text("SELECT COUNT(*) FROM weather_readings WHERE location_key = :k"), {"k": loc["location_key"]}).scalar()
    return int(after - before)


def seed_weather_from_csv(sync_db: Session) -> dict[str, Any]:
    """Open-Meteo historical hourly export for Bhubaneswar shipped in data/raw (no network)."""
    path = resolve_path(settings.DATA_DIR) / "raw" / "open_meteo_bhubaneswar_hourly.csv"
    raw = pd.read_csv(path, skiprows=3)
    df = pd.DataFrame(
        {
            # Open-Meteo export is in local time (Asia/Kolkata); store UTC.
            "ts": pd.to_datetime(raw["time"]).dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC"),
            "temperature_c": raw["temperature_2m (°C)"],
            "humidity_pct": raw["relative_humidity_2m (%)"],
            "rain_mm": raw["rain (mm)"],
            "apparent_temp_c": raw["apparent_temperature (°C)"],
        }
    ).dropna(subset=["temperature_c"])
    inserted = _upsert_weather(sync_db, df, BHUBANESWAR, "OPEN_METEO_CSV")
    return {"source_rows": len(df), "inserted": inserted}


def fetch_open_meteo_history(sync_db: Session, start: str, end: str, loc: dict[str, Any] = BHUBANESWAR) -> dict[str, Any]:
    """Live Open-Meteo historical archive API (CC BY 4.0, no key) -> weather_readings."""
    resp = httpx.get(
        OPEN_METEO_ARCHIVE_URL,
        params={
            "latitude": loc["lat"],
            "longitude": loc["lon"],
            "start_date": start,
            "end_date": end,
            "hourly": "temperature_2m,relative_humidity_2m,rain,apparent_temperature",
            "timezone": "UTC",
        },
        timeout=30,
    )
    resp.raise_for_status()
    h = resp.json()["hourly"]
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(h["time"]).tz_localize("UTC"),
            "temperature_c": h["temperature_2m"],
            "humidity_pct": h["relative_humidity_2m"],
            "rain_mm": h["rain"],
            "apparent_temp_c": h["apparent_temperature"],
        }
    ).dropna(subset=["temperature_c"])
    return {"source_rows": len(df), "inserted": _upsert_weather(sync_db, df, loc, "OPEN_METEO_API")}


def bootstrap_ai_pipeline(sync_db: Session, retrain: bool = False) -> dict[str, Any]:
    """Phase 1–4 in order: weather seed, SOP pgvector index, NLP parse backlog, train (if needed), score."""
    from app.modules.knowledge.sop_store import ingest_sop_corpus
    from app.modules.nlp.signals import persist_pending_signals
    from app.modules.risk_ml.predictor import RiskPredictor
    from app.modules.risk_ml.service import _run_ml_scoring_in_process
    from app.modules.risk_ml.trainer import train_all

    out: dict[str, Any] = {"started_at": datetime.now(UTC).isoformat()}
    out["weather"] = seed_weather_from_csv(sync_db)
    out["sop_index"] = ingest_sop_corpus(sync_db)
    out["nlp_signals_parsed"] = persist_pending_signals(sync_db)
    if retrain or not RiskPredictor.bundle_exists():
        m = train_all(sync_db)
        out["model"] = {k: m[k] for k in ("model_version", "holdout_30d", "cox_concordance_index_holdout")}
    scored = _run_ml_scoring_in_process(None, "BOOTSTRAP")
    out["scored"] = {k: scored[k] for k in ("scored_count", "model_version")}
    out["queue_rows"] = scored.get("queue_rows", [])
    return out


if __name__ == "__main__":
    import asyncio
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from app.db.redis_client import redis_manager
    from app.db.session import SyncSessionLocal

    with SyncSessionLocal() as s:
        result = bootstrap_ai_pipeline(s, retrain="--retrain" in sys.argv)
    rows = result.pop("queue_rows")

    async def _sync() -> None:
        await redis_manager.invalidate_subdivision_queue()
        await redis_manager.sync_priority_queue(rows, replace=True)
        await redis_manager.close()

    asyncio.run(_sync())
    print(result)
