import uuid
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.modules.vision_inspector.detector import (
    VISION_CLASSES,
    VisionNotActivated,
    detect,
)

router = APIRouter(prefix="/vision", tags=["Phase-2 Vision Inspection (YOLOv8-nano)"])


@router.post("/inspect/{photo_id}")
async def inspect_field_photo(photo_id: uuid.UUID, db: AsyncSession = Depends(get_db)) -> dict:
    """Run YOLOv8-nano on a lineman photo already uploaded via /dispatch/field/photos."""
    path = (
        await db.execute(text("SELECT storage_path FROM work_order_photos WHERE photo_id = :p"), {"p": photo_id})
    ).scalar()
    if path is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    try:
        dets = await run_in_threadpool(detect, path)
    except VisionNotActivated as exc:
        raise HTTPException(status_code=503, detail=f"Phase-2 vision not activated: {exc}") from exc
    return {"photo_id": str(photo_id), "classes": list(VISION_CLASSES), "detections": [asdict(d) for d in dets]}
