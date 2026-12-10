from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.dsa.sliding_window import (
    EWMAThermalCoupler,
    SlidingWindowOverloadTracker,
    WelfordOnlineStats,
)

FEATURE_COLUMNS: list[str] = [
    "overload_hrs_85_7d",
    "overload_hrs_85_30d",
    "overload_hrs_100_30d",
    "max_load_pct_30d",
    "max_consecutive_overload_slots",
    "avg_unbalance_30d",
    "max_unbalance_30d",
    "thermal_decoupling_c",
    "max_oil_temp_c",
    "age_years",
    "is_aluminum_winding",
    "rated_kva",
    "unresolved_fault_count",
    "oil_leak_count_60d",
    "ht_fuse_count_60d",
    "bushing_count_60d",
    "max_nlp_severity",
    "vendor_repeat_failures",
    "load_zscore_anomaly",
    "nlp_pca_0",
    "nlp_pca_1",
]

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "overload_hrs_85_7d": "7-day overload hours (>85% kVA)",
    "overload_hrs_85_30d": "30-day overload hours (>85% kVA)",
    "overload_hrs_100_30d": "30-day severe overload (>100% kVA)",
    "max_load_pct_30d": "Peak 30-day loading (%)",
    "max_consecutive_overload_slots": "Sustained continuous overload streak",
    "avg_unbalance_30d": "30-day avg R-Y-B phase unbalance (%)",
    "max_unbalance_30d": "Peak R-Y-B phase unbalance (%)",
    "thermal_decoupling_c": "Oil thermal-to-load decoupling (°C)",
    "max_oil_temp_c": "Peak top-oil temperature (°C)",
    "age_years": "Asset service age (years)",
    "is_aluminum_winding": "Aluminum winding thermal sensitivity",
    "rated_kva": "Transformer kVA rating",
    "unresolved_fault_count": "Unresolved lineman fault notes",
    "oil_leak_count_60d": "Oil seepage / leak notes (60d)",
    "ht_fuse_count_60d": "HT/DO fuse blow history (60d)",
    "bushing_count_60d": "Bushing spark / crack flags (60d)",
    "max_nlp_severity": "Lineman work-note severity score",
    "vendor_repeat_failures": "Repair-vendor repeat failures (90d)",
    "load_zscore_anomaly": "Sudden load/neutral Z-score anomaly",
    "nlp_pca_0": "Work-note semantic fault signal A",
    "nlp_pca_1": "Work-note semantic fault signal B",
}


def extract_feature_dataframe(sync_db: Session, subdivision_code: str | None = None) -> pd.DataFrame:
    """
    Aggregates relational asset metadata, TimescaleDB 15-min telemetry, and NLP logs
    into a unified ML feature matrix using SlidingWindowOverloadTracker, Welford, and EWMA.
    """
    assets_sql = text(
        """
        SELECT
            dt.dt_id::text AS dt_id,
            dt.dt_code,
            f.subdivision_code,
            dt.rated_kva,
            dt.install_date,
            dt.winding_type,
            dt.replacement_cost_inr::float AS replacement_cost_inr,
            dt.criticality_weight,
            dt.status,
            COALESCE(rv.repeat_failures_90d, 0) AS vendor_repeat_failures
        FROM distribution_transformers dt
        JOIN feeders f ON f.feeder_id = dt.feeder_id
        LEFT JOIN repair_vendors rv ON rv.vendor_id = dt.last_repair_vendor_id
        WHERE (CAST(:subdiv AS text) IS NULL OR f.subdivision_code = CAST(:subdiv AS text))
          AND dt.status != 'DECOMMISSIONED'
        """
    )
    asset_rows = sync_db.execute(assets_sql, {"subdiv": subdivision_code}).mappings().all()
    if not asset_rows:
        return pd.DataFrame()

    # Batch fetch 30-day telemetry ordered by (dt_id, ts ASC) for streaming DSA pass
    tel_sql = text(
        """
        SELECT
            dt_id::text AS dt_id,
            ts,
            load_pct,
            phase_unbalance_pct,
            oil_temp_c,
            ambient_temp_c
        FROM dt_loading_telemetry
        WHERE ts >= now() - INTERVAL '30 days' AND sensor_fault_flag = FALSE
        ORDER BY dt_id, ts ASC
        """
    )
    tel_rows = sync_db.execute(tel_sql).mappings().all()
    tel_by_dt: dict[str, list[dict[str, Any]]] = {}
    for r in tel_rows:
        tel_by_dt.setdefault(r["dt_id"], []).append(dict(r))

    # Batch fetch 180-day maintenance logs + historical failure label
    logs_sql = text(
        """
        SELECT
            dt_id::text AS dt_id,
            logged_at,
            fault_categories,
            severity_score,
            embedding_pca8,
            is_failure_event,
            is_resolved
        FROM maintenance_logs
        WHERE logged_at >= now() - INTERVAL '180 days'
        ORDER BY dt_id, logged_at DESC
        """
    )
    log_rows = sync_db.execute(logs_sql).mappings().all()
    logs_by_dt: dict[str, list[dict[str, Any]]] = {}
    for r in log_rows:
        logs_by_dt.setdefault(r["dt_id"], []).append(dict(r))

    now_utc = datetime.now(UTC)
    cutoff_7d = now_utc.timestamp() - 7 * 86400
    cutoff_60d = now_utc.timestamp() - 60 * 86400

    records: list[dict[str, Any]] = []
    for asset in asset_rows:
        dt_id = asset["dt_id"]
        age_years = round((now_utc.date() - asset["install_date"]).days / 365.25, 2)

        tracker = SlidingWindowOverloadTracker(window_size=96)
        welford = WelfordOnlineStats(min_samples=12)
        ewma = EWMAThermalCoupler(alpha=0.25)

        overload_85_7d_slots = 0
        overload_85_30d_slots = 0
        overload_100_30d_slots = 0
        max_load_pct = 0.0
        unbal_vals: list[float] = []
        max_oil_temp = 45.0
        max_thermal_decoupling = 0.0
        max_abs_z = 0.0

        for sample in tel_by_dt.get(dt_id, []):
            lp = float(sample["load_pct"])
            ub = float(sample["phase_unbalance_pct"])
            ts_epoch = sample["ts"].timestamp()
            tracker.push(lp)
            z = abs(welford.update(lp))
            max_abs_z = max(max_abs_z, z)

            therm = ewma.update(
                lp,
                float(sample["oil_temp_c"]) if sample["oil_temp_c"] is not None else None,
                float(sample["ambient_temp_c"]) if sample["ambient_temp_c"] is not None else 34.0,
            )
            max_thermal_decoupling = max(max_thermal_decoupling, float(therm["thermal_decoupling_c"]))
            if sample["oil_temp_c"] is not None:
                max_oil_temp = max(max_oil_temp, float(sample["oil_temp_c"]))

            max_load_pct = max(max_load_pct, lp)
            if lp >= 85.0:
                overload_85_30d_slots += 1
                if ts_epoch >= cutoff_7d:
                    overload_85_7d_slots += 1
            if lp >= 100.0:
                overload_100_30d_slots += 1
            unbal_vals.append(ub)

        win_sum = tracker.summary()

        dt_logs = logs_by_dt.get(dt_id, [])
        unresolved_count = 0
        oil_leak_60d = 0
        ht_fuse_60d = 0
        bushing_60d = 0
        max_sev = 0.0
        has_failure_event = asset["status"] == "FAILED"
        pca_acc = np.zeros(8, dtype=float)
        pca_cnt = 0

        for lg in dt_logs:
            if lg["is_failure_event"]:
                has_failure_event = True
            if not lg["is_resolved"]:
                unresolved_count += 1
            max_sev = max(max_sev, float(lg["severity_score"] or 0.0))
            if lg["logged_at"].timestamp() >= cutoff_60d:
                cats = set(lg["fault_categories"] or [])
                if "oil_leak" in cats:
                    oil_leak_60d += 1
                if "ht_fuse" in cats:
                    ht_fuse_60d += 1
                if "bushing_crack" in cats:
                    bushing_60d += 1
            if lg["embedding_pca8"]:
                pca_acc += np.array(lg["embedding_pca8"], dtype=float)
                pca_cnt += 1

        if pca_cnt > 0:
            pca_acc /= pca_cnt

        records.append(
            {
                "dt_id": dt_id,
                "dt_code": asset["dt_code"],
                "subdivision_code": asset["subdivision_code"],
                "replacement_cost_inr": float(asset["replacement_cost_inr"]),
                "criticality_weight": float(asset["criticality_weight"]),
                "overload_hrs_85_7d": round(overload_85_7d_slots * 0.25, 2),
                "overload_hrs_85_30d": round(overload_85_30d_slots * 0.25, 2),
                "overload_hrs_100_30d": round(overload_100_30d_slots * 0.25, 2),
                "max_load_pct_30d": round(max_load_pct, 2),
                "max_consecutive_overload_slots": int(win_sum.max_streak_above_85),
                "avg_unbalance_30d": round(float(np.mean(unbal_vals)) if unbal_vals else 0.0, 2),
                "max_unbalance_30d": round(float(np.max(unbal_vals)) if unbal_vals else 0.0, 2),
                "thermal_decoupling_c": round(max_thermal_decoupling, 2),
                "max_oil_temp_c": round(max_oil_temp, 2),
                "age_years": age_years,
                "is_aluminum_winding": 1 if asset["winding_type"] == "AL" else 0,
                "rated_kva": int(asset["rated_kva"]),
                "unresolved_fault_count": unresolved_count,
                "oil_leak_count_60d": oil_leak_60d,
                "ht_fuse_count_60d": ht_fuse_60d,
                "bushing_count_60d": bushing_60d,
                "max_nlp_severity": round(max_sev, 4),
                "vendor_repeat_failures": int(asset["vendor_repeat_failures"]),
                "load_zscore_anomaly": round(max_abs_z, 3),
                "nlp_pca_0": round(float(pca_acc[0]), 4),
                "nlp_pca_1": round(float(pca_acc[1]), 4),
                "target_failed": 1 if (has_failure_event or (max_sev >= 0.85 and overload_85_30d_slots >= 20)) else 0,
            }
        )

    return pd.DataFrame(records)
