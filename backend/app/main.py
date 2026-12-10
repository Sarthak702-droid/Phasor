import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.config import get_settings
from app.db.redis_client import redis_manager
from app.db.session import async_engine
from app.modules.agent_orchestrator.router import router as agent_router
from app.modules.agent_orchestrator.service import agent_orchestrator
from app.modules.assets.router import router as assets_router
from app.modules.auth.router import router as auth_router
from app.modules.auth.service import require_current_user
from app.modules.dispatch.router import router as dispatch_router
from app.modules.ingestion.router import router as ingestion_router
from app.modules.iot.router import router as iot_router
from app.modules.knowledge.router import router as knowledge_router
from app.modules.nlp.router import router as nlp_router
from app.modules.risk_ml.router import router as risk_router
from app.modules.risk_ml.router import transformers_router
from app.modules.risk_ml.service import shutdown_ml_process_pool
from app.modules.vision_inspector.router import router as vision_router

settings = get_settings()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    await redis_manager.connect()
    yield
    shutdown_ml_process_pool()
    await agent_orchestrator.close()
    await redis_manager.close()
    await async_engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="Predictive Asset Intelligence & Crew Dispatch Engine for Distribution Transformers (PS4)",
    lifespan=lifespan,
    # Do not publish the API map in production.
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,  # auth is a Bearer header, never cookies
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
)

# Every human-facing router requires a valid human Bearer token. /auth (login) is public by design and
# /iot enforces its own split auth (ESP32 M2M token for telemetry, human token for reads/WebSocket).
AUTHENTICATED = [Depends(require_current_user)]

app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
app.include_router(dispatch_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(assets_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(ingestion_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(nlp_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(risk_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(transformers_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(iot_router, prefix=settings.API_V1_PREFIX)
app.include_router(knowledge_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(agent_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)
app.include_router(vision_router, prefix=settings.API_V1_PREFIX, dependencies=AUTHENTICATED)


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
