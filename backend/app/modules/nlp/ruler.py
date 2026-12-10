"""
Stage 1 — deterministic utility-term extraction with a spaCy EntityRuler.

The EntityRuler's PhraseMatcher is a token-trie matcher; overlapping matches are
resolved longest-span-first, so "silica gel blue" (ROUTINE_OK) beats "silica gel".
Patterns reuse the existing Hinglish/DISCOM lexicon and add spec terms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import spacy
from spacy.language import Language

from app.modules.nlp.lexicon import HINDI_ENGLISH_PATTERNS
from app.modules.nlp.taxonomy import FINE_TO_SPEC

# (phrase, fine_category, severity_weight, canonical label)
_EXTRA_PATTERNS: list[tuple[str, str, float, str]] = [
    ("bushing", "bushing_crack", 0.70, "Bushing Issue"),
    ("bushing se oil", "oil_leak", 0.92, "Oil Leak at Bushing"),
    ("sparking", "bushing_crack", 0.78, "Sparking"),
    ("spark", "bushing_crack", 0.74, "Sparking"),
    ("flashover", "bushing_crack", 0.92, "Flashover"),
    ("tapak raha", "oil_leak", 0.86, "Oil Dripping"),
    ("oil dripping", "oil_leak", 0.90, "Oil Dripping"),
    ("oil spill", "oil_leak", 0.88, "Oil Spill"),
    ("humming", "overload_trip", 0.74, "Abnormal Humming"),
    ("loud humming", "overload_trip", 0.80, "Loud Humming"),
    ("buzzing", "overload_trip", 0.70, "Abnormal Buzzing"),
    ("overheating", "overload_trip", 0.84, "Overheating"),
    ("overload", "overload_trip", 0.78, "Overload"),
    ("neutral burnt", "neutral_fault", 0.90, "Burnt Neutral"),
    ("neutral burn", "neutral_fault", 0.88, "Burnt Neutral"),
    ("tap changer", "silica_gel", 0.70, "Tap Changer Defect"),
    ("tap changer stuck", "silica_gel", 0.76, "Tap Changer Stuck"),
    ("insulation", "earthing_fail", 0.72, "Insulation Stress"),
    ("ir low", "earthing_fail", 0.78, "Low Insulation Resistance"),
    ("megger low", "earthing_fail", 0.78, "Low Insulation Resistance"),
    ("fuse blown", "ht_fuse", 0.84, "Fuse Blown"),
    ("fuse blow", "ht_fuse", 0.84, "Fuse Blown"),
    ("fuse", "ht_fuse", 0.70, "Fuse Operation"),
    ("tripping", "overload_trip", 0.76, "Tripping"),
    # Routine / healthy observations (longest-match wins over fault fragments).
    ("silica gel blue", "routine_ok", 0.05, "Silica Gel Healthy"),
    ("routine pm", "routine_ok", 0.05, "Routine PM"),
    ("pm done", "routine_ok", 0.05, "Routine PM"),
    ("check ok", "routine_ok", 0.05, "Inspection OK"),
    ("all ok", "routine_ok", 0.05, "Inspection OK"),
    ("sab theek", "routine_ok", 0.05, "Inspection OK"),
    ("no abnormality", "routine_ok", 0.05, "No Abnormality"),
    ("normal condition", "routine_ok", 0.05, "Normal Condition"),
]

_NEGATION_BEFORE = {"no", "not", "without", "never", "koi"}
_NEGATION_AFTER = {"nahi", "nahin", "nai", "absent"}

_REPEAT_ORDINAL_RE = re.compile(r"\b(\d+)\s*(?:st|nd|rd|th)?\s*(?:time|times|baar|bar)\b", re.IGNORECASE)
_REPEAT_WORDS_RE = re.compile(
    r"\b(baar baar|bar bar|phir se|fir se|dobara|again|repeated(?:ly)?|recurring|third time|second time)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RuleEntity:
    text: str
    fine_category: str
    spec_category: str
    severity_weight: float
    canonical: str
    start_char: int
    end_char: int


def _all_patterns() -> list[tuple[str, str, float, str]]:
    merged: dict[str, tuple[str, str, float, str]] = {}
    for p in HINDI_ENGLISH_PATTERNS:
        merged[p.phrase.lower()] = (p.phrase.lower(), p.category, p.severity_weight, p.canonical_label)
    for phrase, cat, w, label in _EXTRA_PATTERNS:
        merged[phrase.lower()] = (phrase.lower(), cat, w, label)
    return list(merged.values())


@lru_cache(maxsize=1)
def _build() -> tuple[Language, dict[str, tuple[str, float, str]]]:
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True})
    meta: dict[str, tuple[str, float, str]] = {}
    patterns = []
    for idx, (phrase, cat, weight, label) in enumerate(_all_patterns()):
        pid = f"p{idx}"
        meta[pid] = (cat, weight, label)
        patterns.append({"label": FINE_TO_SPEC.get(cat, "ROUTINE_OK"), "pattern": phrase, "id": pid})
    ruler.add_patterns(patterns)
    return nlp, meta


def extract_entities(text: str) -> list[RuleEntity]:
    nlp, meta = _build()
    doc = nlp(text)
    out: list[RuleEntity] = []
    for ent in doc.ents:
        cat, weight, label = meta[ent.ent_id_]
        before = {t.lower_ for t in doc[max(ent.start - 2, 0) : ent.start]}
        after = {t.lower_ for t in doc[ent.end : ent.end + 2]}
        if cat != "routine_ok" and (before & _NEGATION_BEFORE or after & _NEGATION_AFTER):
            continue
        out.append(
            RuleEntity(
                text=ent.text,
                fine_category=cat,
                spec_category=ent.label_,
                severity_weight=weight,
                canonical=label,
                start_char=ent.start_char,
                end_char=ent.end_char,
            )
        )
    return out


def in_text_repeat_hint(text: str) -> int:
    """Number of *prior* occurrences implied by phrases like "3rd time" or "baar baar"."""
    best = 0
    for m in _REPEAT_ORDINAL_RE.finditer(text):
        best = max(best, int(m.group(1)) - 1)
    if _REPEAT_WORDS_RE.search(text):
        best = max(best, 1)
    return min(best, 10)
