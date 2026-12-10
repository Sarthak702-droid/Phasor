from typing import Any

# Maps extracted NLP fault categories & SHAP signals to concrete field actions + spare parts
FAULT_PLAYBOOK: dict[str, dict[str, Any]] = {
    "oil_leak": {
        "step": "Inspect tank welded seams, drain plug & conservator gasket; test oil dielectric strength (BDV > 30 kV) and top-up",
        "spares": ["20L Transformer Dielectric Oil", "Cork/Nitrile Gasket Kit", "Oil Sealant"],
        "hi_step": "Tank aur gasket ki oil leakage check karein, oil BDV test karke dielectric oil top-up karein",
    },
    "ht_fuse": {
        "step": "Inspect 11 kV DO/HG fuse barrel, replace burnt fuse wire with calibrated rated element & verify horn gap clearance",
        "spares": ["11 kV HT Fuse Element Set", "DO Fuse Carrier"],
        "hi_step": "11 kV HT/DO fuse barrel check karein aur sahi rating ka fuse wire badlein",
    },
    "bushing_crack": {
        "step": "Clean HV/LV porcelain bushings, inspect for hairline cracks or carbon tracking, replace damaged bushing & arcing horns",
        "spares": ["11 kV HV Porcelain Bushing", "LV Brass Stud & Bushing Kit"],
        "hi_step": "HV/LV bushing saaf karein, crack ya spark nishan dikhe toh bushing badlein",
    },
    "earthing_fail": {
        "step": "Measure earth pit resistance (< 2 Ohm target), tighten GI earth strip to body & neutral, pour salt-charcoal water if dry",
        "spares": ["GI Earthing Strip Clamp", "25kg Salt-Charcoal Pit Mix"],
        "hi_step": "Earthing pit resistance check karein (< 2 Ohm) aur neutral/body earth patti tight karein",
    },
    "phase_unbalance": {
        "step": "Measure R-Y-B phase currents with clamp meter; shift excess single-phase LT feeders to lightly loaded phase",
        "spares": ["4-Core LT Piercing Connectors", "PG Clamps"],
        "hi_step": "Clamp meter se R-Y-B current naapein aur heavy phase ka load halke phase par shift karein",
    },
    "jumper_loose": {
        "step": "De-energize & tighten red-hot PG clamps, palm connectors, and LT/HT jumpers using torque spanner; apply contact grease",
        "spares": ["Bimetallic PG Clamp Set", "Contact Oxide Grease"],
        "hi_step": "Garam/dhile jumper aur PG clamp ko tight karein aur contact grease lagayein",
    },
    "neutral_fault": {
        "step": "Inspect neutral bushing lug & neutral earthing continuity immediately to prevent consumer over-voltage damage",
        "spares": ["Heavy-Duty Neutral Lug", "Copper Flexible Earthing Braids"],
        "hi_step": "Neutral bushing lug aur neutral earthing connection turant check aur tight karein",
    },
    "silica_gel": {
        "step": "Replace saturated pink silica gel breather crystals with fresh blue/orange crystals and top up breather oil cup",
        "spares": ["1 kg Silica Gel (Blue/Orange)", "Breather Oil Cup Seal"],
        "hi_step": "Pink ho chuke silica gel ko naye blue silica gel se badlein",
    },
    "overload_trip": {
        "step": "Verify MCCB/ACB trip setting against rated kVA, inspect LT cable lugs for thermal charring, plan load splitting",
        "spares": ["LT MCCB Thermal Trip Module", "Al/Cu Cable Lugs"],
        "hi_step": "MCCB trip setting aur LT cable lugs check karein; load divide karne ki report dein",
    },
    "ab_switch": {
        "step": "Align 11 kV AB switch blades, lubricate operating rod mechanism, and dress pitted copper contacts",
        "spares": ["AB Switch Male/Female Contact Set"],
        "hi_step": "AB switch blade alignment aur operating handle check karein",
    },
}


def generate_smart_checklist(
    fault_categories: list[str],
    shap_drivers: list[dict[str, Any]],
    max_unbalance_pct: float = 0.0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Auto-generates a fault-tailored 4-step inspection checklist & spare parts list (USP 1).
    """
    ordered_cats = list(dict.fromkeys(fault_categories))

    # Infer categories from top SHAP drivers if no explicit work-note tag exists
    for drv in shap_drivers:
        feat = drv.get("feature", "")
        if "oil_leak" in feat or "thermal_decoupling" in feat or "thermal_residual" in feat:
            if "oil_leak" not in ordered_cats:
                ordered_cats.append("oil_leak")
        elif "unbalance" in feat and max_unbalance_pct >= 18.0:
            if "phase_unbalance" not in ordered_cats:
                ordered_cats.append("phase_unbalance")
        elif "ht_fuse" in feat or "fuse_trip" in feat:
            if "ht_fuse" not in ordered_cats:
                ordered_cats.append("ht_fuse")
        elif "bushing" in feat:
            if "bushing_crack" not in ordered_cats:
                ordered_cats.append("bushing_crack")
        elif "overload" in feat:
            if "overload_trip" not in ordered_cats:
                ordered_cats.append("overload_trip")

    if "earthing_fail" not in ordered_cats:
        ordered_cats.append("earthing_fail")
    if "phase_unbalance" not in ordered_cats and max_unbalance_pct >= 15.0:
        ordered_cats.append("phase_unbalance")

    checklist: list[dict[str, Any]] = []
    spares_set: dict[str, None] = {}

    for idx, cat in enumerate(ordered_cats[:4], start=1):
        pb = FAULT_PLAYBOOK.get(cat)
        if not pb:
            continue
        checklist.append(
            {
                "step_no": idx,
                "category": cat,
                "instruction_en": pb["step"],
                "instruction_hi": pb["hi_step"],
                "completed": False,
            }
        )
        for sp in pb["spares"]:
            spares_set[sp] = None

    # Always guarantee 4 actionable steps
    fallback_steps = [
        (
            "thermovision_scan",
            "Capture thermal IR scan / verify top-oil temperature & tank radiator circulation",
            "Top-oil temperature aur radiator fin circulation check karein",
        ),
        (
            "safety_clearance",
            "Verify pole danger-plate, fencing & record post-inspection clamp-meter R-Y-B readings",
            "Pole safety check karein aur kaam ke baad R-Y-B clamp meter reading note karein",
        ),
    ]
    for cat, en_txt, hi_txt in fallback_steps:
        if len(checklist) >= 4:
            break
        checklist.append(
            {
                "step_no": len(checklist) + 1,
                "category": cat,
                "instruction_en": en_txt,
                "instruction_hi": hi_txt,
                "completed": False,
            }
        )

    return checklist, list(spares_set.keys())
