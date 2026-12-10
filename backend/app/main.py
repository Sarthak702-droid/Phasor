from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.config import get_settings
from app.db.redis_client import redis_manager
from app.db.session import async_engine
from app.modules.assets.router import router as assets_router
from app.modules.auth.router import router as auth_router
from app.modules.dispatch.router import router as dispatch_router
from app.modules.ingestion.router import router as ingestion_router
from app.modules.iot.router import router as iot_router
from app.modules.nlp.router import router as nlp_router
from app.modules.risk_ml.router import router as risk_router
from app.modules.risk_ml.service import shutdown_ml_process_pool

settings = get_settings()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    await redis_manager.connect()
    yield
    shutdown_ml_process_pool()
    await redis_manager.close()
    await async_engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="Predictive Asset Intelligence & Crew Dispatch Engine for Distribution Transformers (PS4)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
app.include_router(dispatch_router, prefix=settings.API_V1_PREFIX)
app.include_router(assets_router, prefix=settings.API_V1_PREFIX)
app.include_router(ingestion_router, prefix=settings.API_V1_PREFIX)
app.include_router(nlp_router, prefix=settings.API_V1_PREFIX)
app.include_router(risk_router, prefix=settings.API_V1_PREFIX)
app.include_router(iot_router, prefix=settings.API_V1_PREFIX)


@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    db_ok = False
    redis_ok = False
    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    try:
        r = await redis_manager.connect()
        redis_ok = bool(await r.ping())
    except Exception:
        redis_ok = False

    return {
        "status": "ok" if (db_ok and redis_ok) else "degraded",
        "timescaledb_postgis": db_ok,
        "redis": redis_ok,
    }
