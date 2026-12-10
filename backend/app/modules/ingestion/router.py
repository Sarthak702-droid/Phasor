import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import PlainTextResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.modules.auth.service import require_roles
from app.modules.ingestion.schemas import IngestionJobOut, QuarantineRowOut
from app.modules.ingestion.service import CSV_TEMPLATES, IngestionService

router = APIRouter(prefix="/ingestion", tags=["Data Ingestion Studio"])


@router.post("/preview/{source_type}", dependencies=[Depends(require_roles("DATA_ADMIN", "OPS_HEAD", "SUBDIV_ENGINEER"))])
async def preview_csv(
    source_type: str,
    file: UploadFile = File(...),
) -> dict:
    return await IngestionService.preview_csv(source_type, file)


@router.post(
    "/upload/{source_type}",
    response_model=IngestionJobOut,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles("DATA_ADMIN", "OPS_HEAD", "SUBDIV_ENGINEER"))],
)
async def upload_csv(
    source_type: str,
    file: UploadFile = File(...),
    trigger_rescore: bool = Query(default=True),
    db: AsyncSession = Depends(get_db),
):
    return await IngestionService.process_csv_upload(db, source_type, file, trigger_rescore)


@router.get("/jobs", response_model=list[IngestionJobOut])
async def list_ingestion_jobs(
    limit: int = Query(default=30, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    return await IngestionService.list_jobs(db, limit=limit)


@router.get("/jobs/{job_id}", response_model=IngestionJobOut)
async def get_ingestion_job(job_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    return await IngestionService.get_job(db, job_id)


@router.get("/jobs/{job_id}/quarantine", response_model=list[QuarantineRowOut])
async def get_quarantine_report(job_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    return await IngestionService.get_quarantine_rows(db, job_id)


@router.get("/templates/{source_type}", response_class=PlainTextResponse)
async def download_csv_template(source_type: str):
    if source_type not in CSV_TEMPLATES:
        raise HTTPException(status_code=404, detail=f"No template for '{source_type}'")
    return PlainTextResponse(
        content=CSV_TEMPLATES[source_type],
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=phasor_{source_type}_template.csv"},
    )
