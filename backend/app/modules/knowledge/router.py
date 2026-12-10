from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import SyncSessionLocal, get_db
from app.modules.auth.service import require_roles
from app.modules.knowledge.sop_store import ingest_sop_corpus, search_sop_manuals
from app.modules.nlp.taxonomy import SPEC_CATEGORIES

router = APIRouter(prefix="/knowledge", tags=["SOP Knowledge Base (pgvector RAG)"])


@router.post("/sop/ingest")
async def ingest_sops(_user: dict = Depends(require_roles("DATA_ADMIN", "OPS_HEAD"))) -> dict:
    def _run() -> dict:
        with SyncSessionLocal() as s:
            return ingest_sop_corpus(s)

    try:
        return await run_in_threadpool(_run)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/sop/search")
async def search_sops(
    fault_type: str = Query(..., pattern="^(" + "|".join(SPEC_CATEGORIES) + ")$"),
    kva_rating: int = Query(default=100, ge=1, le=100000),
    q: str | None = Query(default=None, max_length=300),
    k: int = Query(default=5, ge=1, le=20),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    return await search_sop_manuals(db, fault_type, kva_rating, query=q, k=k)
