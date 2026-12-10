from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.modules.nlp.lexicon import FAULT_CATEGORIES
from app.modules.nlp.semantic_classifier import get_semantic_classifier
from app.modules.nlp.service import nlp_service
from app.modules.nlp.signals import parse_note

router = APIRouter(prefix="/nlp", tags=["NLP Fault Extraction"])


class ParseNoteRequest(BaseModel):
    raw_work_note: str = Field(..., min_length=1, max_length=2000)


@router.post("/parse")
async def parse_work_note(body: ParseNoteRequest) -> dict:
    return nlp_service.parse(body.raw_work_note)


@router.get("/taxonomy")
async def get_fault_taxonomy() -> dict:
    return {"categories": FAULT_CATEGORIES}


class FaultSignalRequest(BaseModel):
    note_text: str = Field(..., min_length=1, max_length=2000)


@router.post("/signal")
async def parse_fault_signal(body: FaultSignalRequest) -> dict:
    """Spec §4.1: spaCy EntityRuler + sentence-embedding classifier -> structured fault signal."""
    sig = await run_in_threadpool(parse_note, body.note_text)
    return {
        "detected_entities": sig.detected_entities,
        "fault_category": sig.fault_category,
        "nlp_severity_score": sig.nlp_severity_score,
        "in_text_repeat_hint": sig.in_text_repeat_hint,
        "parse_stage": sig.stage,
        "semantic_category": sig.semantic_category,
        "semantic_confidence": sig.semantic_confidence,
        "entity_spans": sig.entity_spans,
    }


@router.get("/classifier-metrics")
async def get_classifier_metrics() -> dict:
    clf = await run_in_threadpool(get_semantic_classifier)
    return {"embed_model": clf.bundle.get("embed_model"), "trained_at": clf.bundle.get("trained_at"), **clf.metrics}
