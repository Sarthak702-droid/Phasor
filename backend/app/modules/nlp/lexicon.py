from app.core.dsa.fault_aho_corasick import FaultPattern

# 12 Standardized Indian Utility Fault Categories (PRD FR-2)
FAULT_CATEGORIES: dict[str, dict[str, str | float]] = {
    "oil_leak": {"label": "Oil Leakage / Seepage", "base_weight": 0.90},
    "ht_fuse": {"label": "HT Fuse Blown / Flashover", "base_weight": 0.85},
    "bushing_crack": {"label": "Bushing Crack / Sparking", "base_weight": 0.88},
    "earthing_fail": {"label": "Earthing Failure / High Resistance", "base_weight": 0.78},
    "phase_unbalance": {"label": "Severe R-Y-B Phase Unbalance", "base_weight": 0.75},
    "jumper_loose": {"label": "Loose Jumper / Hot Clamp", "base_weight": 0.72},
    "ab_switch": {"label": "AB Switch / Horn Gap Fault", "base_weight": 0.68},
    "silica_gel": {"label": "Silica Gel Saturated / Breather Issue", "base_weight": 0.62},
    "overload_trip": {"label": "Repeated Overload Tripping", "base_weight": 0.82},
    "neutral_fault": {"label": "Neutral Floating / Burnt", "base_weight": 0.86},
    "theft_hook": {"label": "Unauthorized Hook / Kundi Tapping", "base_weight": 0.65},
    "corrosion": {"label": "Tank / Radiator Corrosion & Heating", "base_weight": 0.58},
}

# Indian Lineman Hinglish + Regional + DISCOM Shorthand Lexicon
HINDI_ENGLISH_PATTERNS: list[FaultPattern] = [
    # 1. oil_leak
    FaultPattern("oil leak", "oil_leak", 0.92, "Oil Leakage"),
    FaultPattern("oil leakage", "oil_leak", 0.94, "Oil Leakage"),
    FaultPattern("oil seepage", "oil_leak", 0.86, "Oil Seepage"),
    FaultPattern("oil tapak", "oil_leak", 0.92, "Oil Leakage"),
    FaultPattern("tel tapak", "oil_leak", 0.92, "Oil Leakage"),
    FaultPattern("tel beh", "oil_leak", 0.93, "Oil Leakage"),
    FaultPattern("oil level low", "oil_leak", 0.89, "Low Oil Level"),
    FaultPattern("oil kam", "oil_leak", 0.88, "Low Oil Level"),
    FaultPattern("gasket leak", "oil_leak", 0.85, "Gasket Oil Leak"),
    FaultPattern("conservator leak", "oil_leak", 0.88, "Conservator Oil Leak"),
    FaultPattern("oil topup needed", "oil_leak", 0.80, "Low Oil Level"),

    # 2. ht_fuse
    FaultPattern("ht fuse", "ht_fuse", 0.85, "HT Fuse Fault"),
    FaultPattern("ht fuse blown", "ht_fuse", 0.90, "HT Fuse Blown"),
    FaultPattern("fuse uda", "ht_fuse", 0.88, "HT Fuse Blown"),
    FaultPattern("fuse gaya", "ht_fuse", 0.86, "HT Fuse Blown"),
    FaultPattern("do fuse", "ht_fuse", 0.84, "DO Fuse Blown"),
    FaultPattern("hg fuse", "ht_fuse", 0.84, "HG Fuse Fault"),
    FaultPattern("lt fuse blown", "ht_fuse", 0.78, "LT Fuse Blown"),
    FaultPattern("fuse melting", "ht_fuse", 0.82, "Fuse Melting"),

    # 3. bushing_crack
    FaultPattern("bushing crack", "bushing_crack", 0.90, "Bushing Cracked"),
    FaultPattern("bushing spark", "bushing_crack", 0.92, "Bushing Sparking"),
    FaultPattern("bushing flashover", "bushing_crack", 0.95, "Bushing Flashover"),
    FaultPattern("bushing toot", "bushing_crack", 0.89, "Bushing Broken"),
    FaultPattern("bushing carbon", "bushing_crack", 0.84, "Bushing Carbon Deposit"),
    FaultPattern("hv bushing", "bushing_crack", 0.82, "HV Bushing Issue"),
    FaultPattern("lv bushing", "bushing_crack", 0.79, "LV Bushing Issue"),

    # 4. earthing_fail
    FaultPattern("earthing fail", "earthing_fail", 0.82, "Earthing Failure"),
    FaultPattern("earthing weak", "earthing_fail", 0.76, "Weak Earthing"),
    FaultPattern("earth nahi", "earthing_fail", 0.80, "Missing Earthing"),
    FaultPattern("earthing open", "earthing_fail", 0.83, "Open Earthing"),
    FaultPattern("earth resistance high", "earthing_fail", 0.80, "High Earth Resistance"),
    FaultPattern("la earthing", "earthing_fail", 0.82, "LA Earthing Fault"),

    # 5. phase_unbalance
    FaultPattern("phase unbalance", "phase_unbalance", 0.78, "Phase Unbalance"),
    FaultPattern("unbalance", "phase_unbalance", 0.72, "Phase Unbalance"),
    FaultPattern("r phase heavy", "phase_unbalance", 0.76, "R-Phase Overloaded"),
    FaultPattern("y phase heavy", "phase_unbalance", 0.76, "Y-Phase Overloaded"),
    FaultPattern("b phase heavy", "phase_unbalance", 0.76, "B-Phase Overloaded"),
    FaultPattern("ek phase down", "phase_unbalance", 0.82, "Single Phasing"),
    FaultPattern("single phasing", "phase_unbalance", 0.84, "Single Phasing"),

    # 6. jumper_loose
    FaultPattern("jumper loose", "jumper_loose", 0.75, "Loose Jumper"),
    FaultPattern("jumper dhila", "jumper_loose", 0.75, "Loose Jumper"),
    FaultPattern("jumper spark", "jumper_loose", 0.82, "Jumper Sparking"),
    FaultPattern("pg clamp loose", "jumper_loose", 0.74, "Loose PG Clamp"),
    FaultPattern("palm connector", "jumper_loose", 0.72, "Connector Heating"),
    FaultPattern("red hot", "jumper_loose", 0.88, "Red-Hot Terminal"),
    FaultPattern("terminal garam", "jumper_loose", 0.83, "Hot Terminal"),

    # 7. ab_switch
    FaultPattern("ab switch", "ab_switch", 0.70, "AB Switch Fault"),
    FaultPattern("ab sw", "ab_switch", 0.68, "AB Switch Fault"),
    FaultPattern("horn gap", "ab_switch", 0.72, "Horn Gap Misaligned"),
    FaultPattern("ab blade", "ab_switch", 0.74, "AB Switch Blade Arcing"),

    # 8. silica_gel
    FaultPattern("silica gel", "silica_gel", 0.62, "Silica Gel Issue"),
    FaultPattern("pink gel", "silica_gel", 0.68, "Silica Gel Saturated (Pink)"),
    FaultPattern("breather", "silica_gel", 0.60, "Breather Choked"),
    FaultPattern("moisture", "silica_gel", 0.72, "Moisture Ingress"),

    # 9. overload_trip
    FaultPattern("overload trip", "overload_trip", 0.84, "Overload Trip"),
    FaultPattern("bar bar trip", "overload_trip", 0.86, "Repeated Tripping"),
    FaultPattern("mccb trip", "overload_trip", 0.80, "MCCB Tripping"),
    FaultPattern("heavy load", "overload_trip", 0.75, "Heavy Load Stress"),
    FaultPattern("peak load", "overload_trip", 0.74, "Peak Load Exceeded"),
    FaultPattern("humming sound", "overload_trip", 0.82, "Core Humming / Overload"),
    FaultPattern("dtr garam", "overload_trip", 0.85, "DTR Overheating"),

    # 10. neutral_fault
    FaultPattern("neutral fault", "neutral_fault", 0.88, "Neutral Fault"),
    FaultPattern("neutral loose", "neutral_fault", 0.86, "Loose Neutral"),
    FaultPattern("neutral jal", "neutral_fault", 0.90, "Burnt Neutral"),
    FaultPattern("neutral break", "neutral_fault", 0.92, "Broken Neutral"),
    FaultPattern("neutral floating", "neutral_fault", 0.89, "Floating Neutral"),

    # 11. theft_hook
    FaultPattern("kundi", "theft_hook", 0.68, "Direct Hook Tapping"),
    FaultPattern("hook tapping", "theft_hook", 0.68, "Direct Hook Tapping"),
    FaultPattern("theft", "theft_hook", 0.65, "Unauthorized Tapping"),

    # 12. corrosion
    FaultPattern("tank rust", "corrosion", 0.60, "Tank Corrosion"),
    FaultPattern("radiator choke", "corrosion", 0.70, "Radiator Cooling Blocked"),
    FaultPattern("fin rust", "corrosion", 0.58, "Radiator Fin Corrosion"),
    FaultPattern("body garam", "corrosion", 0.74, "Tank Overheating"),
]
