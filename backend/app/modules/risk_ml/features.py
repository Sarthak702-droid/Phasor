"""
P3.0 Physics-informed feature engineering (spec §4.2).

`compute_dt_features` is a pure function used by BOTH the training-fleet simulator and
the live DB extractor, so train/serve feature skew is impossible by construction.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.modules.risk_ml.physics import (
    aging_acceleration_factor,
    equivalent_aging,
    hotspot_from_measured_top_oil,
    simulate_top_oil_and_hotspot,
    three_phase_unbalance_index,
)

WINDOWS_DAYS: tuple[int, ...] = (7, 14, 30, 90)
MAX_SAMPLE_GAP_HOURS = 3.0
NLP_FAULT_COUNT_FEATURES: dict[str, str] = {
    "OIL_LEAK": "oil_leak_signals_60d",
    "BUSHING_FAULT": "bushing_signals_60d",
    "THERMAL_OVERLOAD": "thermal_signals_60d",
    "INSULATION_STRESS": "insulation_signals_60d",
    "FUSE_TRIP": "fuse_trip_signals_60d",
}

FEATURE_COLUMNS: list[str] = [
    # IEEE C57.91 thermal ageing
    "aging_factor_30d",
    "aging_factor_90d",
    "hotspot_max_c_30d",
    "oil_temp_max_c_30d",
    "thermal_residual_c_7d",
    # Multi-window load stress
    *[f"load_{stat}_{w}d" for w in WINDOWS_DAYS for stat in ("mean", "p95", "max")],
    *[f"overload_hrs_85_{w}d" for w in WINDOWS_DAYS],
    # Electrical
    "unbalance_idx_mean_30d",
    "unbalance_idx_p95_30d",
    "load_zscore_anomaly_7d",
    # Weather-load interaction
    "ambient_max_c_30d",
    "ambient_x_peak_load",
    "humidity_mean_30d",
    "humidity_x_bushing",
    # NLP & maintenance recency
    "nlp_severity_max_90d",
    "repeat_symptom_count_30d",
    *NLP_FAULT_COUNT_FEATURES.values(),
    "days_since_last_pm",
    "age_years",
    "rated_kva",
    "is_aluminum_winding",
    "vendor_repeat_failures",
    "telemetry_coverage_days",
]

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "aging_factor_30d": "Insulation Ageing Rate (IEEE C57.91, 30d)",
    "aging_factor_90d": "Insulation Ageing Rate (IEEE C57.91, 90d)",
    "hotspot_max_c_30d": "Peak Winding Hot-Spot",
    "oil_temp_max_c_30d": "Peak Top-Oil Temperature",
    "thermal_residual_c_7d": "Excess Oil Heating vs Physics Model",
    "unbalance_idx_mean_30d": "Avg 3-Phase Current Unbalance",
    "unbalance_idx_p95_30d": "Peak 3-Phase Current Unbalance",
    "load_zscore_anomaly_7d": "Sudden Load Deviation",
    "ambient_max_c_30d": "Peak Ambient Temperature",
    "ambient_x_peak_load": "Heatwave x Peak Load Stress",
    "humidity_mean_30d": "Avg Relative Humidity",
    "humidity_x_bushing": "Humidity x Bushing Distress",
    "nlp_severity_max_90d": "Lineman Note Severity",
    "repeat_symptom_count_30d": "Repeat Symptom Reports",
    "oil_leak_signals_60d": "Oil Leak Reports (60d)",
    "bushing_signals_60d": "Bushing Fault Reports (60d)",
    "thermal_signals_60d": "Overheating/Overload Reports (60d)",
    "insulation_signals_60d": "Insulation/Moisture Reports (60d)",
    "fuse_trip_signals_60d": "Fuse Trip Reports (60d)",
    "days_since_last_pm": "Days Since Preventive Maintenance",
    "age_years": "Transformer Age",
    "rated_kva": "Rated Capacity",
    "is_aluminum_winding": "Aluminium Winding",
    "vendor_repeat_failures": "Repair-Vendor Repeat Failures",
    "telemetry_coverage_days": "Telemetry History Available",
}
for _w in WINDOWS_DAYS:
    FEATURE_HUMAN_LABELS[f"load_mean_{_w}d"] = f"Average Loading ({_w}d)"
    FEATURE_HUMAN_LABELS[f"load_p95_{_w}d"] = f"P95 Loading ({_w}d)"
    FEATURE_HUMAN_LABELS[f"load_max_{_w}d"] = f"Peak Loading ({_w}d)"
    FEATURE_HUMAN_LABELS[f"overload_hrs_85_{_w}d"] = f"Sustained Peak Overload ({_w}d)"

FEATURE_UNITS: dict[str, str] = {
    "hotspot_max_c_30d": "°C",
    "oil_temp_max_c_30d": "°C",
    "thermal_residual_c_7d": "°C",
    "ambient_max_c_30d": "°C",
    "humidity_mean_30d": "%",
    "days_since_last_pm": "days",
    "age_years": "yrs",
    "rated_kva": "kVA",
    "telemetry_coverage_days": "days",
}


def format_feature_value(name: str, value: float | None) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if name.startswith("overload_hrs"):
        return f"{value:.0f} hrs"
    if name.startswith("load_"):
        return f"{value:.0f}% of rated kVA"
    if name.startswith("unbalance_idx"):
        return f"{value * 100:.0f}% unbalance"
    if name.startswith("aging_factor"):
        return f"{value:.2f}x normal ageing"
    if name == "is_aluminum_winding":
        return "Yes" if value >= 0.5 else "No"
    if name.endswith("_signals_60d") or name in {"repeat_symptom_count_30d", "vendor_repeat_failures"}:
        return f"{int(round(value))}"
    unit = FEATURE_UNITS.get(name)
    return f"{value:.1f} {unit}" if unit else f"{value:.2f}"


def _sample_hours(ts: pd.Series) -> np.ndarray:
    if len(ts) == 0:
        return np.zeros(0)
    diffs = ts.diff().dt.total_seconds().to_numpy() / 3600.0
    med = float(np.nanmedian(diffs[1:])) if len(diffs) > 1 else 0.25
    diffs[0] = med if np.isfinite(med) else 0.25
    return np.clip(np.nan_to_num(diffs, nan=0.25), 0.0, MAX_SAMPLE_GAP_HOURS)


def compute_dt_features(
    telemetry: pd.DataFrame,
    signals: pd.DataFrame,
    asset: dict[str, Any],
    as_of: datetime,
    humidity_mean_30d: float | None = None,
) -> dict[str, float]:
    """
    telemetry: ts (tz-aware), load_pct, i_r, i_y, i_b, oil_temp_c?, ambient_temp_c?  (sorted by ts)
    signals:   reported_at, fault_category, nlp_severity_score, repeat_symptom_count_30d
    asset:     rated_kva, age_years, is_aluminum_winding, vendor_repeat_failures, days_since_last_pm
    """
    f: dict[str, float] = {c: np.nan for c in FEATURE_COLUMNS}
    tel = telemetry[telemetry["ts"] <= as_of] if len(telemetry) else telemetry
    tel = tel[tel["ts"] > as_of - timedelta(days=90)] if len(tel) else tel

    if len(tel):
        ts = tel["ts"].reset_index(drop=True)
        load = tel["load_pct"].to_numpy(dtype=float)
        hours = _sample_hours(ts)
        ambient = tel["ambient_temp_c"].to_numpy(dtype=float) if "ambient_temp_c" in tel else np.full(len(tel), np.nan)
        ambient_filled = np.where(np.isfinite(ambient), ambient, np.nanmean(ambient) if np.isfinite(ambient).any() else 30.0)
        oil = tel["oil_temp_c"].to_numpy(dtype=float) if "oil_temp_c" in tel else np.full(len(tel), np.nan)
        k = np.clip(load / 100.0, 0.0, 3.0)
        model_top_oil, model_hotspot = simulate_top_oil_and_hotspot(k, ambient_filled, hours * 60.0)
        hotspot = np.where(np.isfinite(oil), hotspot_from_measured_top_oil(np.nan_to_num(oil), k), model_hotspot)
        aaf = aging_acceleration_factor(hotspot)
        unb = three_phase_unbalance_index(
            tel["i_r"].to_numpy(dtype=float), tel["i_y"].to_numpy(dtype=float), tel["i_b"].to_numpy(dtype=float)
        )
        age_days = ((as_of - ts).dt.total_seconds() / 86400.0).to_numpy()
        f["telemetry_coverage_days"] = round(float(hours.sum()) / 24.0, 2)

        for w in WINDOWS_DAYS:
            m = age_days <= w
            obs_h = float(hours[m].sum())
            if obs_h < min(24.0, w * 24.0 * 0.15) or not m.any():
                continue
            lw = load[m]
            f[f"load_mean_{w}d"] = float(np.average(lw, weights=np.clip(hours[m], 1e-6, None)))
            f[f"load_p95_{w}d"] = float(np.percentile(lw, 95))
            f[f"load_max_{w}d"] = float(lw.max())
            over_h = float(hours[m][lw >= 85.0].sum())
            f[f"overload_hrs_85_{w}d"] = over_h * (w * 24.0 / obs_h)
            if w in (30, 90):
                f[f"aging_factor_{w}d"] = equivalent_aging(aaf[m], hours[m])[0]
            if w == 30:
                f["hotspot_max_c_30d"] = float(hotspot[m].max())
                om = oil[m]
                f["oil_temp_max_c_30d"] = float(np.nanmax(om)) if np.isfinite(om).any() else float(model_top_oil[m].max())
                f["unbalance_idx_mean_30d"] = float(unb[m].mean())
                f["unbalance_idx_p95_30d"] = float(np.percentile(unb[m], 95))
                am = ambient[m]
                if np.isfinite(am).any():
                    f["ambient_max_c_30d"] = float(np.nanmax(am))
                    f["ambient_x_peak_load"] = f["ambient_max_c_30d"] * f["load_p95_30d"] / 100.0

        m7 = age_days <= 7
        if m7.any() and np.isfinite(oil[m7]).any():
            f["thermal_residual_c_7d"] = float(np.nanmean(oil[m7] - model_top_oil[m7]))
        ref = load[~m7] if (~m7).sum() >= 12 else load
        sd = float(ref.std())
        if m7.any() and sd > 1e-6:
            f["load_zscore_anomaly_7d"] = float(np.max(np.abs(load[m7] - ref.mean()) / sd))

    if humidity_mean_30d is not None and np.isfinite(humidity_mean_30d):
        f["humidity_mean_30d"] = float(humidity_mean_30d)

    sig = signals
    if len(sig):
        sig = sig[(sig["reported_at"] <= as_of) & (sig["reported_at"] > as_of - timedelta(days=90))]
    if len(sig):
        sig_age = (as_of - sig["reported_at"]).dt.total_seconds() / 86400.0
        faults = sig["fault_category"] != "ROUTINE_OK"
        f["nlp_severity_max_90d"] = float(sig.loc[faults, "nlp_severity_score"].max()) if faults.any() else 0.05
        recent = faults & (sig_age <= 30)
        f["repeat_symptom_count_30d"] = float(sig.loc[recent, "repeat_symptom_count_30d"].max()) if recent.any() else 0.0
        in60 = sig_age <= 60
        for cat, col in NLP_FAULT_COUNT_FEATURES.items():
            f[col] = float(((sig["fault_category"] == cat) & in60).sum())
    else:
        f["nlp_severity_max_90d"] = 0.0
        f["repeat_symptom_count_30d"] = 0.0
        for col in NLP_FAULT_COUNT_FEATURES.values():
            f[col] = 0.0

    if np.isfinite(f["humidity_mean_30d"]):
        f["humidity_x_bushing"] = f["humidity_mean_30d"] * (1.0 if f["bushing_signals_60d"] > 0 else 0.0)

    f["days_since_last_pm"] = float(asset.get("days_since_last_pm", np.nan) if asset.get("days_since_last_pm") is not None else np.nan)
    f["age_years"] = float(asset["age_years"])
    f["rated_kva"] = float(asset["rated_kva"])
    f["is_aluminum_winding"] = float(asset["is_aluminum_winding"])
    f["vendor_repeat_failures"] = float(asset.get("vendor_repeat_failures", 0) or 0)
    return {k: (round(float(v), 4) if np.isfinite(v) else np.nan) for k, v in f.items()}


def extract_feature_dataframe(
    sync_db: Session,
    subdivision_code: str | None = None,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Fleet feature matrix from TimescaleDB telemetry, parsed NLP signals, weather and asset master."""
    as_of = as_of or datetime.now(UTC)
    assets = sync_db.execute(
        text(
            """
            SELECT
                dt.dt_id::text AS dt_id, dt.dt_code, f.subdivision_code, dt.rated_kva, dt.install_date,
                dt.winding_type, dt.replacement_cost_inr::float AS replacement_cost_inr,
                dt.criticality_weight, dt.lat, dt.lon,
                COALESCE(rv.repeat_failures_90d, 0) AS vendor_repeat_failures,
                GREATEST(
                    (SELECT MAX(wo.closed_at) FROM dispatch_work_orders wo
                      WHERE wo.dt_id = dt.dt_id AND wo.status IN ('VERIFIED_CLOSED', 'FALSE_ALARM_CLOSED')),
                    (SELECT MAX(ps.reported_at) FROM parsed_maintenance_signals ps
                      WHERE ps.dt_id = dt.dt_id AND ps.fault_category = 'ROUTINE_OK')
                ) AS last_pm_at
            FROM distribution_transformers dt
            JOIN feeders f ON f.feeder_id = dt.feeder_id
            LEFT JOIN repair_vendors rv ON rv.vendor_id = dt.last_repair_vendor_id
            WHERE (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
              AND dt.status != 'DECOMMISSIONED'
            """
        ),
        {"subdiv": subdivision_code},
    ).mappings().all()
    if not assets:
        return pd.DataFrame()

    ids = [a["dt_id"] for a in assets]
    tel = pd.DataFrame(
        sync_db.execute(
            text(
                """
                SELECT dt_id::text AS dt_id, ts, load_pct, i_r, i_y, i_b, oil_temp_c, ambient_temp_c
                FROM dt_loading_telemetry
                WHERE dt_id = ANY(CAST(:ids AS uuid[]))
                  AND ts > CAST(:as_of AS timestamptz) - INTERVAL '90 days' AND ts <= CAST(:as_of AS timestamptz)
                  AND sensor_fault_flag = FALSE
                ORDER BY dt_id, ts
                """
            ),
            {"ids": ids, "as_of": as_of},
        ).mappings().all(),
        columns=["dt_id", "ts", "load_pct", "i_r", "i_y", "i_b", "oil_temp_c", "ambient_temp_c"],
    )
    sig = pd.DataFrame(
        sync_db.execute(
            text(
                """
                SELECT dt_id::text AS dt_id, reported_at, fault_category, nlp_severity_score, repeat_symptom_count_30d
                FROM parsed_maintenance_signals
                WHERE dt_id = ANY(CAST(:ids AS uuid[]))
                  AND reported_at > CAST(:as_of AS timestamptz) - INTERVAL '90 days'
                  AND reported_at <= CAST(:as_of AS timestamptz)
                """
            ),
            {"ids": ids, "as_of": as_of},
        ).mappings().all(),
        columns=["dt_id", "reported_at", "fault_category", "nlp_severity_score", "repeat_symptom_count_30d"],
    )
    humidity = sync_db.execute(
        text(
            """
            SELECT AVG(humidity_pct) FROM weather_readings
            WHERE ts > CAST(:as_of AS timestamptz) - INTERVAL '30 days' AND ts <= CAST(:as_of AS timestamptz)
            """
        ),
        {"as_of": as_of},
    ).scalar()

    for df, col in ((tel, "ts"), (sig, "reported_at")):
        if len(df):
            df[col] = pd.to_datetime(df[col], utc=True)
    for c in ("load_pct", "i_r", "i_y", "i_b", "oil_temp_c", "ambient_temp_c"):
        tel[c] = pd.to_numeric(tel[c], errors="coerce")
    tel_by = dict(tuple(tel.groupby("dt_id"))) if len(tel) else {}
    sig_by = dict(tuple(sig.groupby("dt_id"))) if len(sig) else {}
    empty_tel = tel.iloc[0:0]
    empty_sig = sig.iloc[0:0]

    records: list[dict[str, Any]] = []
    for a in assets:
        last_pm = a["last_pm_at"]
        asset = {
            "rated_kva": a["rated_kva"],
            "age_years": (as_of.date() - a["install_date"]).days / 365.25,
            "is_aluminum_winding": 1 if a["winding_type"] == "AL" else 0,
            "vendor_repeat_failures": a["vendor_repeat_failures"],
            "days_since_last_pm": (as_of - last_pm).total_seconds() / 86400.0 if last_pm else None,
        }
        feats = compute_dt_features(
            tel_by.get(a["dt_id"], empty_tel),
            sig_by.get(a["dt_id"], empty_sig),
            asset,
            as_of,
            humidity_mean_30d=float(humidity) if humidity is not None else None,
        )
        records.append(
            {
                "dt_id": a["dt_id"],
                "dt_code": a["dt_code"],
                "subdivision_code": a["subdivision_code"],
                "replacement_cost_inr": float(a["replacement_cost_inr"]),
                "criticality_weight": float(a["criticality_weight"]),
                **feats,
            }
        )
    return pd.DataFrame(records)
