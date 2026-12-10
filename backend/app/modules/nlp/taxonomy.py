"""PHASOR spec fault taxonomy (6 classes) and its mapping from the 12 fine-grained lexicon categories."""

from typing import Literal

FaultCategory = Literal[
    "OIL_LEAK",
    "BUSHING_FAULT",
    "THERMAL_OVERLOAD",
    "INSULATION_STRESS",
    "FUSE_TRIP",
    "ROUTINE_OK",
]

SPEC_CATEGORIES: tuple[str, ...] = (
    "OIL_LEAK",
    "BUSHING_FAULT",
    "THERMAL_OVERLOAD",
    "INSULATION_STRESS",
    "FUSE_TRIP",
    "ROUTINE_OK",
)

# Base severity of a confirmed symptom in each class (used by Stage-2 semantic fallback).
CATEGORY_BASE_SEVERITY: dict[str, float] = {
    "OIL_LEAK": 0.90,
    "BUSHING_FAULT": 0.88,
    "THERMAL_OVERLOAD": 0.82,
    "FUSE_TRIP": 0.80,
    "INSULATION_STRESS": 0.72,
    "ROUTINE_OK": 0.05,
}

FINE_TO_SPEC: dict[str, str] = {
    "oil_leak": "OIL_LEAK",
    "bushing_crack": "BUSHING_FAULT",
    "overload_trip": "THERMAL_OVERLOAD",
    "phase_unbalance": "THERMAL_OVERLOAD",
    "jumper_loose": "THERMAL_OVERLOAD",
    "neutral_fault": "THERMAL_OVERLOAD",
    "theft_hook": "THERMAL_OVERLOAD",
    "corrosion": "THERMAL_OVERLOAD",
    "silica_gel": "INSULATION_STRESS",
    "earthing_fail": "INSULATION_STRESS",
    "ht_fuse": "FUSE_TRIP",
    "ab_switch": "FUSE_TRIP",
    "routine_ok": "ROUTINE_OK",
}

# Spec category -> fine-grained playbook keys understood by the existing checklist generator.
SPEC_TO_PLAYBOOK: dict[str, list[str]] = {
    "OIL_LEAK": ["oil_leak"],
    "BUSHING_FAULT": ["bushing_crack"],
    "THERMAL_OVERLOAD": ["overload_trip", "phase_unbalance", "jumper_loose"],
    "INSULATION_STRESS": ["silica_gel", "earthing_fail"],
    "FUSE_TRIP": ["ht_fuse"],
    "ROUTINE_OK": [],
}
