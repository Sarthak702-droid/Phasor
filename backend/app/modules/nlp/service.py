import hashlib
import math
import re
from dataclasses import asdict
from typing import Any

from app.core.dsa.fault_aho_corasick import FaultTrieMatcher
from app.modules.nlp.lexicon import FAULT_CATEGORIES, HINDI_ENGLISH_PATTERNS

_WHITESPACE_RE = re.compile(r"\s+")
_CATEGORY_ORDER = list(FAULT_CATEGORIES.keys())


class WorkNoteNLPService:
    """
    Zero-API-cost local NLP parser combining:
      1. Compiled Aho-Corasick Automaton for O(L + Z) Hinglish & DISCOM fault extraction
      2. Severity scoring with multi-fault compounding
      3. Deterministic 8-dim semantic projection (PCA-8 compatible feature vector)
    """

    def __init__(self) -> None:
        self._matcher = FaultTrieMatcher(HINDI_ENGLISH_PATTERNS)

    @staticmethod
    def normalize_text(raw: str) -> str:
        return _WHITESPACE_RE.sub(" ", raw.strip())

    @staticmethod
    def note_hash(raw: str) -> str:
        norm = WorkNoteNLPService.normalize_text(raw).lower()
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_embedding_pca8(
        text: str, category_weights: dict[str, float]
    ) -> list[float]:
        """
        Lightweight CPU-only deterministic 8-dim semantic vector combining
        fault-category projections + character trigram hashing (signed random projection).
        Matches the PRD's 8 NLP features without external LLM calls or GPU requirements.
        """
        vec = [0.0] * 8
        for idx, cat in enumerate(_CATEGORY_ORDER):
            w = category_weights.get(cat, 0.0)
            if w > 0.0:
                vec[idx % 8] += w
                vec[(idx * 3 + 1) % 8] += 0.5 * w

        lowered = text.lower()
        for i in range(max(len(lowered) - 2, 0)):
            trigram = lowered[i : i + 3]
            h = int.from_bytes(hashlib.blake2b(trigram.encode("utf-8"), digest_size=4).digest(), "little")
            dim = h & 7
            sign = 1.0 if ((h >> 3) & 1) == 0 else -1.0
            vec[dim] += sign * 0.08

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 5) for v in vec]

    def parse(self, raw_work_note: str) -> dict[str, Any]:
        normalized = self.normalize_text(raw_work_note)
        matches = self._matcher.extract(raw_work_note)

        category_weights: dict[str, float] = {}
        tags_payload: list[dict[str, Any]] = []
        for m in matches:
            prev = category_weights.get(m.category, 0.0)
            if m.severity_weight > prev:
                category_weights[m.category] = m.severity_weight
            tags_payload.append(asdict(m))

        categories = sorted(category_weights.keys())
        if category_weights:
            top_w = max(category_weights.values())
            multi_bonus = min(0.15, 0.05 * max(len(category_weights) - 1, 0))
            severity_score = round(min(1.0, top_w + multi_bonus), 4)
        else:
            severity_score = 0.05

        emb = self.compute_embedding_pca8(normalized, category_weights)

        return {
            "normalized_note": normalized,
            "note_hash": self.note_hash(raw_work_note),
            "nlp_fault_tags": tags_payload,
            "fault_categories": categories,
            "severity_score": severity_score,
            "embedding_pca8": emb,
        }


nlp_service = WorkNoteNLPService()
