from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.modules.nlp.lexicon import FAULT_CATEGORIES
from app.modules.nlp.service import nlp_service

router = APIRouter(prefix="/nlp", tags=["NLP Fault Extraction"])


class ParseNoteRequest(BaseModel):
    raw_work_note: str = Field(..., min_length=1, max_length=2000)


@router.post("/parse")
async def parse_work_note(body: ParseNoteRequest) -> dict:
    return nlp_service.parse(body.raw_work_note)


@router.get("/taxonomy")
async def get_fault_taxonomy() -> dict:
    return {"categories": FAULT_CATEGORIES}
