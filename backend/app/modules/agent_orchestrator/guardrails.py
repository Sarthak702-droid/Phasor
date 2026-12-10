"""Deterministic guardrails applied to every LLM output before it can enter the graph state."""

from __future__ import annotations

import re
from typing import Any

import orjson

from app.modules.nlp.taxonomy import SPEC_CATEGORIES

_NUM_RE = re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?")
# Numbers that are structural rather than readings (horizons, list sizes, voltage class).
_ALLOWED_CONSTANTS = {1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 11.0, 14.0, 30.0, 60.0, 90.0, 100.0, 415.0}


def evidence_numbers(evidence: Any) -> list[float]:
    return [float(x) for x in _NUM_RE.findall(orjson.dumps(evidence, default=str).decode())]


def ungrounded_numbers(generated: str, evidence: Any) -> list[str]:
    """Every number in an LLM brief must match an evidence value (within rounding) — never invent readings."""
    ev = evidence_numbers(evidence)
    bad = []
    for tok in _NUM_RE.findall(generated):
        v = float(tok)
        if v in _ALLOWED_CONSTANTS:
            continue
        if any(abs(v - e) <= max(0.051 * abs(e), 0.6) or abs(v - e * 100.0) <= 0.6 for e in ev):
            continue
        bad.append(tok)
    return bad


def validate_fault_category(value: Any, supported: set[str]) -> str | None:
    """LLM-proposed fault must be in the taxonomy AND supported by retrieved evidence."""
    if isinstance(value, str) and value in SPEC_CATEGORIES and value in supported:
        return value
    return None


def validate_step_selection(selected: Any, candidates: dict[str, dict[str, Any]]) -> list[str]:
    """Keep only step IDs that exist in the retrieved SOP candidates (each carries its chunk citation)."""
    if not isinstance(selected, list):
        return []
    out: list[str] = []
    for sid in selected:
        if isinstance(sid, str) and sid in candidates and sid not in out:
            out.append(sid)
    return out
