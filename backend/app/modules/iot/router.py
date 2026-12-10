import asyncio
import uuid

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.redis_client import redis_manager
from app.db.session import get_db
from app.modules.auth.service import AuthService, require_current_user, require_roles
from app.modules.iot.schemas import IoTTelemetryPayload
from app.modules.iot.service import IoTTelemetryService

router = APIRouter(prefix="/iot", tags=["Phase-2 Live IoT Telemetry"])
# Human reads require a human token; telemetry POST requires the ESP32 M2M token (enforced in the service).
HUMAN = [Depends(require_current_user)]


@router.post("/telemetry")
async def ingest_iot_telemetry(
    body: IoTTelemetryPayload,
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await IoTTelemetryService.ingest_telemetry(db, body, authorization=authorization)


@router.get("/nodes", dependencies=HUMAN)
async def list_iot_nodes(
    subdivision_code: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    return await IoTTelemetryService.list_iot_nodes(db, subdivision_code)


@router.get("/nodes/{dt_id}/stream-history", dependencies=HUMAN)
async def get_iot_stream_history(
    dt_id: uuid.UUID,
    limit: int = Query(default=60, ge=5, le=300),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    return await IoTTelemetryService.get_stream_history(db, dt_id, limit)


@router.get("/alerts", dependencies=HUMAN)
async def list_iot_alerts(
    unacknowledged_only: bool = Query(default=True),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    return await IoTTelemetryService.list_alerts(db, unacknowledged_only)


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_iot_alert(
    alert_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(require_roles("SUBDIV_ENGINEER", "OPS_HEAD", "DATA_ADMIN")),
) -> dict:
    # The acknowledging actor is the authenticated user (not a client-supplied name).
    return await IoTTelemetryService.acknowledge_alert(db, alert_id, actor=user["username"])


@router.websocket("/ws/subdivisions/{subdivision_code}")
async def subdivision_telemetry_ws(websocket: WebSocket, subdivision_code: str) -> None:
    """Live Phase-2 ESP32 telemetry & Rank #1 promotion strip over WebSockets.

    Browsers cannot set Authorization on a WebSocket, so the human token is passed as ?token=...
    Sub-division staff may only subscribe to their own sub-division.
    """
    token = websocket.query_params.get("token")
    try:
        if not token:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing token")
        user = AuthService.decode_token(token)
        if user.get("token_type") == "iot_m2m":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="M2M token not allowed")
        if user.get("role") not in ("OPS_HEAD", "DATA_ADMIN") and user.get("subdivision_code") != subdivision_code:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Outside your sub-division")
    except HTTPException:
        await websocket.close(code=1008)  # policy violation
        return
    await websocket.accept()
    r = await redis_manager.connect()
    pubsub = r.pubsub()
    channel = f"{redis_manager.IOT_PUBSUB_CHANNEL_PREFIX}{subdivision_code}"
    await pubsub.subscribe(channel)

    try:
        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("data"):
                await websocket.send_text(str(msg["data"]))
            else:
                await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()
