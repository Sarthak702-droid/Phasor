"""
Training corpus for the fleet risk / survival / anomaly models.

No public dataset ships per-transformer telemetry *and* failure outcomes, so PHASOR builds a
physics-calibrated training fleet from the real public datasets:

  * Load shape & dynamics  — Hugging Face ETTm1 (69.7k real 15-min transformer load rows)
  * Ambient temp, humidity — Open-Meteo historical hourly weather for Bhubaneswar
  * Incipient-fault states — Kaggle Smart Grid Transformer Faults (9,076 rows, 6 classes);
                             condition severity from insulation resistance & oil moisture
  * Lineman notes          — Kaggle IoT-relay incident reports + Hinglish lexicon, passed
                             through the real NLP parser (so the model learns parser output)
  * Outcomes               — IEEE C57.91 ageing + electrical stress + latent condition drive a
                             proportional-hazards failure process with right-censoring at 90d

Ground-truth labels collected by the closed loop (`dt_fault_history`) are appended to this
corpus at retrain time with a higher sample weight.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

from app.config import get_settings, resolve_path
from app.modules.nlp.semantic_classifier import PARAPHRASES
from app.modules.nlp.signals import parse_notes
from app.modules.risk_ml.features import FEATURE_COLUMNS, compute_dt_features
from app.modules.risk_ml.physics import (
    aging_acceleration_factor,
    equivalent_aging,
    simulate_top_oil_and_hotspot,
    three_phase_unbalance_index,
)

logger = logging.getLogger(__name__)
settings = get_settings()

HISTORY_DAYS = 90
HORIZON_DAYS = 90
STEP_MIN = 30
TARGET_90D_FAILURE_RATE = 0.16
WEIBULL_SHAPE = 1.6  # >1: wear-out, hazard rises over the horizon

KVA_CHOICES = np.array([63, 100, 160, 200, 250, 315, 500])
KVA_PROBS = np.array([0.12, 0.30, 0.20, 0.10, 0.14, 0.10, 0.04])

# Smart Grid latent fault class -> (note categories it produces, oil-temp offset range °C)
LATENT_FAULT_EFFECTS: dict[str, tuple[list[str], tuple[float, float]]] = {
    "Normal": ([], (0.0, 0.0)),
    "Thermal Overheating": (["THERMAL_OVERLOAD"], (4.0, 14.0)),
    "Arcing Fault": (["BUSHING_FAULT", "FUSE_TRIP"], (0.0, 2.0)),
    "Partial Discharge": (["INSULATION_STRESS", "BUSHING_FAULT"], (0.0, 1.5)),
    "Insulation Degradation": (["INSULATION_STRESS"], (0.0, 3.0)),
    "Mechanical Fault": (["THERMAL_OVERLOAD", "OIL_LEAK"], (0.0, 2.0)),
}

RELAY_TEXT_BY_CATEGORY: dict[str, list[str]] = {
    "THERMAL_OVERLOAD": ["Elevated transformer temperature observed.", "Overheating condition identified through thermal sensing."],
    "INSULATION_STRESS": ["Protective relay detected insulation breakdown.", "Unexpected earth leakage detected by relay."],
    "FUSE_TRIP": ["Relay triggered due to excessive current flow.", "Unexpected relay trip event recorded."],
    "ROUTINE_OK": ["System functioning within safe operational range.", "No abnormal thermal activity detected."],
}

HINGLISH_NOTES: dict[str, list[str]] = {
    "OIL_LEAK": ["HT bushing se oil tapak raha", "gasket leak, oil level low", "tel tapak raha tank se", "conservator leak dekha"],
    "BUSHING_FAULT": ["LV bushing spark kar raha", "bushing crack on HV side", "bushing flashover marks", "bushing carbon jama hai"],
    "THERMAL_OVERLOAD": ["loud humming at night", "DTR garam, heavy load", "R phase heavy, overload trip", "neutral burnt at LT side"],
    "INSULATION_STRESS": ["pink gel in breather", "moisture in breather, silica gel pink", "earthing weak, earth resistance high"],
    "FUSE_TRIP": ["DO fuse 3rd time blown", "HT fuse uda raat ko", "fuse gaya phir se", "LT fuse blown during peak"],
    "ROUTINE_OK": ["Routine PM check OK, silica gel blue", "PM done, all ok", "sab theek hai", "no abnormality found"],
}


@dataclass
class SimulatedFleet:
    features: pd.DataFrame  # FEATURE_COLUMNS
    labels: pd.DataFrame  # y_30d, y_60d, y_90d, duration_days, event
    meta: pd.DataFrame  # latent_fault, condition_severity, true_hazard


def _data_dir():
    return resolve_path(settings.DATA_DIR)


@lru_cache(maxsize=1)
def _load_sources() -> dict[str, object]:
    raw = _data_dir() / "raw"
    ett = pd.read_csv(raw / "ettm1_transformer.csv")
    load_raw = (ett["HUFL"].abs() + ett["MUFL"].abs() + ett["LUFL"].abs()).to_numpy()
    unb_jitter = (ett["HULL"].abs() / (ett["HUFL"].abs() + 1.0)).clip(0.0, 0.6).to_numpy()
    ett_oil = ett["OT"].to_numpy()

    w = pd.read_csv(raw / "open_meteo_bhubaneswar_hourly.csv", skiprows=3)
    w = w.dropna(subset=["temperature_2m (°C)"])
    temp_h = w["temperature_2m (°C)"].to_numpy(dtype=float)
    rh_h = w["relative_humidity_2m (%)"].to_numpy(dtype=float)

    sg = pd.read_csv(raw / "smart_grid_transformer_faults" / "Smart_Grid_Transformer_Fault_Dataset.csv")
    ir = sg["insulation_resistance_mohm"].rank(pct=True).to_numpy()
    moist = sg["oil_moisture_ppm"].rank(pct=True).to_numpy()
    sg_sev = np.clip(0.55 * (1.0 - ir) + 0.45 * moist, 0.0, 1.0)
    return {
        "load_raw": load_raw,
        "unb_jitter": unb_jitter,
        "ett_oil": ett_oil,
        "temp_h": temp_h,
        "rh_h": rh_h,
        "sg_type": sg["fault_type"].to_numpy(),
        "sg_sev": sg_sev,
    }


def _note_text(rng: np.random.Generator, category: str, repeat: bool) -> str:
    pools = [HINGLISH_NOTES.get(category, []), PARAPHRASES.get(category, []), RELAY_TEXT_BY_CATEGORY.get(category, [])]
    pool = [p for p in pools if p]
    choice = pool[int(rng.integers(len(pool)))]
    txt = str(choice[int(rng.integers(len(choice)))])
    if repeat and category != "ROUTINE_OK" and rng.random() < 0.5:
        txt += rng.choice([" - phir se", " again", " 2nd time", " baar baar"])
    return txt


def simulate_training_fleet(n: int | None = None, seed: int = 2026) -> SimulatedFleet:
    n = n or settings.RISK_TRAINING_FLEET_SIZE
    rng = np.random.default_rng(seed)
    src = _load_sources()
    steps_per_day = 24 * 60 // STEP_MIN
    hist_steps = HISTORY_DAYS * steps_per_day
    ett_stride = STEP_MIN // 15
    as_of = datetime(2026, 6, 1, tzinfo=UTC)
    ts_index = pd.Series(pd.date_range(end=as_of, periods=hist_steps, freq=f"{STEP_MIN}min", tz="UTC"))

    load_raw: np.ndarray = src["load_raw"]  # type: ignore[assignment]
    unb_jitter: np.ndarray = src["unb_jitter"]  # type: ignore[assignment]
    temp_h: np.ndarray = src["temp_h"]  # type: ignore[assignment]
    rh_h: np.ndarray = src["rh_h"]  # type: ignore[assignment]
    sg_type: np.ndarray = src["sg_type"]  # type: ignore[assignment]
    sg_sev: np.ndarray = src["sg_sev"]  # type: ignore[assignment]
    normal_idx = np.flatnonzero(sg_type == "Normal")
    fault_idx = np.flatnonzero(sg_type != "Normal")

    pending_notes: list[tuple[int, datetime, str]] = []
    dts: list[dict] = []

    for i in range(n):
        # --- Real load shape from ETTm1 ---
        start = int(rng.integers(0, len(load_raw) - hist_steps * ett_stride - 1))
        shape = load_raw[start : start + hist_steps * ett_stride : ett_stride]
        p95 = float(np.percentile(shape, 95)) or 1.0
        peak_util = float(np.clip(rng.lognormal(np.log(0.80), 0.25), 0.35, 1.35))
        load_pct = np.clip(shape / p95 * peak_util * 100.0 + rng.normal(0, 2.0, hist_steps), 2.0, 160.0)
        # --- Real Bhubaneswar weather ---
        w0 = int(rng.integers(0, len(temp_h) - HISTORY_DAYS * 24 - 1))
        hours_idx = np.arange(hist_steps) * STEP_MIN // 60
        ambient = temp_h[w0 + hours_idx] + rng.normal(0, 0.3, hist_steps)
        humidity_mean = float(rh_h[w0 + hours_idx[-30 * steps_per_day :]].mean())
        # --- Asset master ---
        kva = int(rng.choice(KVA_CHOICES, p=KVA_PROBS))
        age = float(rng.uniform(0.5, 30.0))
        aluminum = int(rng.random() < 0.6)
        vendor_rep = int(rng.poisson(0.5))
        days_pm = float(min(rng.exponential(220.0), 1100.0))
        # --- Latent incipient condition sampled from Smart Grid dataset ---
        sg_row = int(rng.choice(fault_idx)) if rng.random() < 0.30 else int(rng.choice(normal_idx))
        latent = str(sg_type[sg_row])
        severity = float(sg_sev[sg_row]) if latent != "Normal" else 0.0
        oil_leak_latent = int(rng.random() < 0.07)
        note_cats, (off_lo, off_hi) = LATENT_FAULT_EFFECTS.get(latent, ([], (0.0, 0.0)))
        oil_offset = float(rng.uniform(off_lo, off_hi)) * (0.5 + severity)
        # --- Electrical: currents with DT-specific unbalance ---
        base_unb = float(np.clip(rng.gamma(2.0, 0.045), 0.01, 0.6))
        a = np.clip(base_unb * (0.6 + unb_jitter[start : start + hist_steps * ett_stride : ett_stride]), 0.0, 0.9)
        i_base = load_pct / 100.0 * kva * 1000.0 / (1.732 * 415.0)
        i_r, i_y, i_b = i_base * (1 + a), i_base * (1 - 0.35 * a), i_base * (1 - 0.65 * a)
        # --- IEEE C57.91 top oil (measured = physics + latent offset + sensor noise) ---
        dt_min = np.full(hist_steps, float(STEP_MIN))
        top_oil, hotspot = simulate_top_oil_and_hotspot(load_pct / 100.0, ambient, dt_min)
        oil_meas = top_oil + oil_offset + rng.normal(0, 0.8, hist_steps)
        hotspot_true = hotspot + oil_offset
        af30, _ = equivalent_aging(aging_acceleration_factor(hotspot_true[-30 * steps_per_day :]), dt_min[-30 * steps_per_day :] / 60.0)
        over30 = float((load_pct[-30 * steps_per_day :] >= 85.0).sum() * STEP_MIN / 60.0)
        unb_p95 = float(np.percentile(three_phase_unbalance_index(i_r, i_y, i_b)[-30 * steps_per_day :], 95))

        # --- True hazard (log-linear proportional hazards) ---
        z = (
            0.80 * float(np.clip(np.log(max(af30, 1e-4)), -4.0, 2.5))
            + 0.008 * over30
            + 3.2 * max(unb_p95 - 0.30, 0.0)
            + (2.0 + 1.8 * severity) * (latent != "Normal")
            + 1.3 * oil_leak_latent
            + 0.035 * age
            + 0.25 * aluminum
            + 0.30 * vendor_rep
            + 0.025 * max(humidity_mean - 65.0, 0.0) * (latent in {"Arcing Fault", "Partial Discharge", "Insulation Degradation"})
            + 0.0012 * days_pm
            + rng.normal(0, 0.35)
        )

        # --- Lineman notes (partially observed symptoms + false alarms + routine PM) ---
        cats: list[str] = []
        if latent != "Normal" and rng.random() < 0.78:
            cats += [str(rng.choice(note_cats)) for _ in range(1 + int(rng.poisson(1.0 + 2.0 * severity)))]
        if oil_leak_latent and rng.random() < 0.8:
            cats += ["OIL_LEAK"] * (1 + int(rng.poisson(0.8)))
        if rng.random() < 0.10:
            cats.append(str(rng.choice(list(HINGLISH_NOTES)[:-1])))
        cats += ["ROUTINE_OK"] * int(rng.poisson(1.2))
        for j, c in enumerate(cats):
            day_back = float(rng.uniform(0, HISTORY_DAYS))
            pending_notes.append((i, as_of - timedelta(days=day_back), _note_text(rng, c, repeat=j > 0)))
            if c == "ROUTINE_OK":
                days_pm = min(days_pm, day_back)

        # Random telemetry history truncation mimics partially onboarded DTs (live fleet ≈ 3 weeks).
        keep_days = float(rng.choice([rng.uniform(5, 30), rng.uniform(30, 90)], p=[0.6, 0.4]))
        keep = int(keep_days * steps_per_day)
        dts.append(
            {
                "tel": pd.DataFrame(
                    {
                        "ts": ts_index.iloc[-keep:].to_numpy(),
                        "load_pct": load_pct[-keep:],
                        "i_r": i_r[-keep:],
                        "i_y": i_y[-keep:],
                        "i_b": i_b[-keep:],
                        "oil_temp_c": oil_meas[-keep:],
                        "ambient_temp_c": ambient[-keep:],
                    }
                ),
                "asset": {
                    "rated_kva": kva,
                    "age_years": age,
                    "is_aluminum_winding": aluminum,
                    "vendor_repeat_failures": vendor_rep,
                    "days_since_last_pm": days_pm,
                },
                "humidity": humidity_mean,
                "z": z,
                "latent": latent,
                "severity": severity,
            }
        )

    # --- Parse every generated note with the production NLP pipeline (cached per unique text) ---
    uniq = sorted({t for _, _, t in pending_notes})
    parsed = dict(zip(uniq, parse_notes(uniq)))
    notes_df = pd.DataFrame(
        [
            {
                "dt": i,
                "reported_at": ts,
                "fault_category": parsed[t].fault_category,
                "nlp_severity_score": parsed[t].nlp_severity_score,
                "hint": parsed[t].in_text_repeat_hint,
            }
            for i, ts, t in pending_notes
        ]
    )
    notes_df["reported_at"] = pd.to_datetime(notes_df["reported_at"], utc=True)
    notes_df = notes_df.sort_values(["dt", "reported_at"]).reset_index(drop=True)
    notes_df["repeat_symptom_count_30d"] = 0
    for (_, _cat), g in notes_df.groupby(["dt", "fault_category"]):
        t = g["reported_at"].to_numpy()
        prior = np.array([((t < t[k]) & (t >= t[k] - np.timedelta64(30, "D"))).sum() for k in range(len(t))])
        notes_df.loc[g.index, "repeat_symptom_count_30d"] = prior + g["hint"].to_numpy()
    notes_df.loc[notes_df["fault_category"] == "ROUTINE_OK", "repeat_symptom_count_30d"] = 0
    notes_by = dict(tuple(notes_df.groupby("dt")))
    empty_notes = notes_df.iloc[0:0]

    # --- Features via the shared serving function ---
    feat_rows = [
        compute_dt_features(d["tel"], notes_by.get(i, empty_notes), d["asset"], as_of, humidity_mean_30d=d["humidity"])
        for i, d in enumerate(dts)
    ]
    X = pd.DataFrame(feat_rows, columns=FEATURE_COLUMNS)

    # --- Outcomes: calibrate baseline hazard so P(fail ≤ 90d) ≈ target, then sample event times ---
    z = np.array([d["z"] for d in dts])
    z = z - z.mean()
    # Weibull proportional hazards: H(t | z) = exp(η + z) · (t / 90)^k
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = float(np.mean(1.0 - np.exp(-np.exp(mid + z))))
        lo, hi = (mid, hi) if rate < TARGET_90D_FAILURE_RATE else (lo, mid)
    scale = np.exp((lo + hi) / 2 + z)
    t_fail = HORIZON_DAYS * (rng.exponential(1.0, size=len(z)) / scale) ** (1.0 / WEIBULL_SHAPE)
    lam = 1.0 - np.exp(-scale * (30.0 / HORIZON_DAYS) ** WEIBULL_SHAPE)  # true P(fail ≤ 30d)
    labels = pd.DataFrame(
        {
            "y_30d": (t_fail <= 30).astype(int),
            "y_60d": (t_fail <= 60).astype(int),
            "y_90d": (t_fail <= HORIZON_DAYS).astype(int),
            "duration_days": np.clip(np.minimum(t_fail, HORIZON_DAYS), 0.5, HORIZON_DAYS),
            "event": (t_fail <= HORIZON_DAYS).astype(int),
        }
    )
    meta = pd.DataFrame(
        {
            "latent_fault": [d["latent"] for d in dts],
            "condition_severity": [d["severity"] for d in dts],
            "true_p30": lam,
        }
    )
    logger.info(
        "Simulated %d-DT training fleet: 30d rate=%.3f 90d rate=%.3f, %d notes parsed",
        n, labels["y_30d"].mean(), labels["y_90d"].mean(), len(notes_df),
    )
    return SimulatedFleet(features=X, labels=labels, meta=meta)
