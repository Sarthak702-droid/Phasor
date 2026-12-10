"""
P2.0 DL NLP log parser: lineman note -> structured fault signal (spec §4.1).

Stage 1 (spaCy EntityRuler) gives high-precision rule hits; Stage 2 (sentence embedding
+ logistic head) adds recall when no rule matches. Results are persisted idempotently to
`parsed_maintenance_signals` (one row per maintenance_logs row).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.modules.nlp.ruler import extract_entities, in_text_repeat_hint
from app.modules.nlp.semantic_classifier import (
    SemanticPrediction,
    get_semantic_classifier,
)
from app.modules.nlp.taxonomy import CATEGORY_BASE_SEVERITY

logger = logging.getLogger(__name__)

PARSER_VERSION = "phasor-nlp-v2"
SEMANTIC_MIN_CONFIDENCE = 0.55


@dataclass
class ParsedSignal:
    detected_entities: list[str]
    fault_category: str
    nlp_severity_score: float
    in_text_repeat_hint: int
    fine_categories: list[str]
    stage: str  # "rule" | "semantic" | "none"
    semantic_category: str | None = None
    semantic_confidence: float | None = None
    entity_spans: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _combine(note: str, semantic: SemanticPrediction | None) -> ParsedSignal:
    ents = extract_entities(note)
    repeat_hint = in_text_repeat_hint(note)
    fault_ents = [e for e in ents if e.spec_category != "ROUTINE_OK"]
    spans = [
        {"text": e.text, "label": e.spec_category, "fine": e.fine_category, "weight": e.severity_weight}
        for e in ents
    ]
    sem_cat = semantic.category if semantic else None
    sem_conf = round(semantic.confidence, 4) if semantic else None

    if fault_ents:
        by_cat: dict[str, float] = {}
        for e in fault_ents:
            by_cat[e.spec_category] = max(by_cat.get(e.spec_category, 0.0), e.severity_weight)
        category = max(by_cat, key=lambda c: by_cat[c])
        severity = by_cat[category]
        severity += min(0.10, 0.05 * (len(by_cat) - 1))
        severity += 0.04 * min(repeat_hint, 3)
        return ParsedSignal(
            detected_entities=sorted({e.canonical for e in fault_ents}),
            fault_category=category,
            nlp_severity_score=round(min(severity, 1.0), 4),
            in_text_repeat_hint=repeat_hint,
            fine_categories=sorted({e.fine_category for e in fault_ents}),
            stage="rule",
            semantic_category=sem_cat,
            semantic_confidence=sem_conf,
            entity_spans=spans,
        )

    if semantic and semantic.category != "ROUTINE_OK" and semantic.confidence >= SEMANTIC_MIN_CONFIDENCE:
        severity = min(0.85, CATEGORY_BASE_SEVERITY[semantic.category] * semantic.confidence)
        severity += 0.04 * min(repeat_hint, 3)
        return ParsedSignal(
            detected_entities=[],
            fault_category=semantic.category,
            nlp_severity_score=round(min(severity, 1.0), 4),
            in_text_repeat_hint=repeat_hint,
            fine_categories=[],
            stage="semantic",
            semantic_category=sem_cat,
            semantic_confidence=sem_conf,
            entity_spans=spans,
        )

    return ParsedSignal(
        detected_entities=sorted({e.canonical for e in ents}),
        fault_category="ROUTINE_OK",
        nlp_severity_score=CATEGORY_BASE_SEVERITY["ROUTINE_OK"],
        in_text_repeat_hint=0,
        fine_categories=[],
        stage="rule" if ents else ("semantic" if semantic else "none"),
        semantic_category=sem_cat,
        semantic_confidence=sem_conf,
        entity_spans=spans,
    )


def parse_notes(notes: list[str], *, use_semantic: bool = True) -> list[ParsedSignal]:
    semantics: list[SemanticPrediction | None] = [None] * len(notes)
    if use_semantic and notes:
        try:
            semantics = list(get_semantic_classifier().predict(notes))
        except Exception as exc:  # degrade to rule-only rather than fail ingestion
            logger.warning("Semantic NLP stage unavailable: %s", exc)
    return [_combine(n, s) for n, s in zip(notes, semantics)]


def parse_note(note: str, *, use_semantic: bool = True) -> ParsedSignal:
    return parse_notes([note], use_semantic=use_semantic)[0]


def persist_pending_signals(sync_db: Session, batch_size: int = 500) -> int:
    """Parse every maintenance_logs row that has no parsed signal yet. Idempotent."""
    total = 0
    while True:
        rows = sync_db.execute(
            text(
                """
                SELECT ml.log_id, ml.dt_id, ml.logged_at, ml.raw_work_note
                FROM maintenance_logs ml
                LEFT JOIN parsed_maintenance_signals ps ON ps.log_id = ml.log_id
                WHERE ps.log_id IS NULL
                ORDER BY ml.logged_at
                LIMIT :lim
                """
            ),
            {"lim": batch_size},
        ).mappings().all()
        if not rows:
            break
        parsed = parse_notes([r["raw_work_note"] for r in rows])
        for r, p in zip(rows, parsed):
            sync_db.execute(
                text(
                    """
                    INSERT INTO parsed_maintenance_signals (
                        log_id, dt_id, reported_at, detected_entities, fault_category,
                        nlp_severity_score, repeat_symptom_count_30d, in_text_repeat_hint,
                        semantic_category, semantic_confidence, parse_stage, entity_spans, parser_version
                    ) VALUES (
                        :log_id, :dt_id, :reported_at, :ents, :cat, :sev, 0, :hint,
                        :sem_cat, :sem_conf, :stage, CAST(:spans AS jsonb), :ver
                    )
                    ON CONFLICT (log_id) DO NOTHING
                    """
                ),
                {
                    "log_id": r["log_id"],
                    "dt_id": r["dt_id"],
                    "reported_at": r["logged_at"],
                    "ents": p.detected_entities,
                    "cat": p.fault_category,
                    "sev": p.nlp_severity_score,
                    "hint": p.in_text_repeat_hint,
                    "sem_cat": p.semantic_category,
                    "sem_conf": p.semantic_confidence,
                    "stage": p.stage,
                    "spans": _json(p.entity_spans),
                    "ver": PARSER_VERSION,
                },
            )
        sync_db.execute(
            text(
                """
                UPDATE parsed_maintenance_signals s
                SET repeat_symptom_count_30d = s.in_text_repeat_hint + (
                    SELECT COUNT(*) FROM parsed_maintenance_signals p
                    WHERE p.dt_id = s.dt_id
                      AND p.fault_category = s.fault_category
                      AND p.reported_at < s.reported_at
                      AND p.reported_at >= s.reported_at - INTERVAL '30 days'
                )
                WHERE s.log_id = ANY(CAST(:ids AS uuid[])) AND s.fault_category <> 'ROUTINE_OK'
                """
            ),
            {"ids": [str(r["log_id"]) for r in rows]},
        )
        sync_db.commit()
        total += len(rows)
        if len(rows) < batch_size:
            break
    if total:
        logger.info("Parsed %d maintenance notes into fault signals", total)
    return total


def _json(obj: Any) -> str:
    import orjson

    return orjson.dumps(obj).decode()
