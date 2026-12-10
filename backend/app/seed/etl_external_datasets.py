"""ETL transformer converting raw downloaded datasets into PHASOR DB/API-ready CSVs."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEEDED_DT_CODES = ["DT-042", "DT-118", "DT-205", "DT-089", "DT-301", "DT-302", "DT-303", "DT-304"]
SEEDED_VENDORS = ["VND-KALINGA", "VND-ODISHA-TR", "VND-MAHANADI"]


def build_ettm1_timescale_telemetry(max_rows: int = 12000) -> Path:
    """Merge ETTm1 15-min load + oil temp with Open-Meteo Bhubaneswar weather -> PHASOR telemetry CSV."""
    ett = pd.read_csv(RAW_DIR / "ettm1_transformer.csv").tail(max_rows).reset_index(drop=True)
    weather = pd.read_csv(RAW_DIR / "open_meteo_bhubaneswar_hourly.csv", skiprows=3)
    weather["time"] = pd.to_datetime(weather["time"])
    weather = weather.dropna(subset=["temperature_2m (°C)"]).reset_index(drop=True)

    # Align ETTm1 rows across the 8 hero/fleet DTs using realistic 100 kVA scaling
    n = len(ett)
    now_base = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    dt_codes = [SEEDED_DT_CODES[i % len(SEEDED_DT_CODES)] for i in range(n)]
    timestamps = [(now_base + timedelta(minutes=15 * (i // len(SEEDED_DT_CODES)))).isoformat() for i in range(n)]

    # Normalize ETT HUFL+MUFL+LUFL active load into 25-118 kVA range
    raw_load = ett["HUFL"].abs() + ett["MUFL"].abs() + ett["LUFL"].abs()
    p95 = float(raw_load.quantile(0.95)) or 1.0
    load_kva = (20.0 + (raw_load / p95) * 85.0).clip(15.0, 125.0).round(2)

    # Derive realistic 3-phase currents (415 V 3-phase) with imbalance proportional to reactive MUFL/HULL ratio
    i_base = (load_kva * 1000.0) / (1.732 * 415.0)
    unbal = (ett["HULL"].abs() / (ett["HUFL"].abs() + 1.0)).clip(0.03, 0.28)
    i_r = (i_base * (1.0 + unbal)).round(2)
    i_y = (i_base * (1.0 - 0.4 * unbal)).round(2)
    i_b = (i_base * (1.0 - 0.6 * unbal)).round(2)

    # Map ETT OT (Oil Temp) + Bhubaneswar ambient temperature
    w_temps = weather["temperature_2m (°C)"].to_numpy()
    ambient_temp = np.array([float(w_temps[i % len(w_temps)]) for i in range(n)]).round(2)
    oil_temp = (ett["OT"].clip(15.0, 95.0) + (ambient_temp - 28.0) * 0.35).clip(32.0, 105.0).round(2)
    oil_level = (94.0 - (oil_temp - 40.0).clip(0, 50) * 0.55).clip(55.0, 98.0).round(1)

    out_df = pd.DataFrame(
        {
            "dt_code": dt_codes,
            "ts": timestamps,
            "load_kva": load_kva,
            "i_r": i_r,
            "i_y": i_y,
            "i_b": i_b,
            "oil_temp_c": oil_temp,
            "ambient_temp_c": ambient_temp,
            "oil_level_pct": oil_level,
        }
    )
    out_path = PROCESSED_DIR / "phasor_ettm1_loading_telemetry.csv"
    out_df.to_csv(out_path, index=False)
    return out_path


def build_maintenance_notes_import(max_rows: int = 1000) -> Path:
    """Join IoT Relay sensor+text + Power System Faults GPS -> PHASOR maintenance_notes CSV."""
    sensor = pd.read_csv(RAW_DIR / "iot_relay_fault_monitoring" / "sensor_dataset.csv")
    text_df = pd.read_csv(RAW_DIR / "iot_relay_fault_monitoring" / "text_dataset.csv")
    merged = pd.merge(
        sensor,
        text_df[["Record_ID", "Incident_Report"]],
        on="Record_ID",
        how="inner",
    ).head(max_rows)

    gps_faults = pd.read_csv(RAW_DIR / "power_system_faults_gps" / "fault_data.csv")

    records: list[dict] = []
    for idx, row in merged.iterrows():
        dt_code = SEEDED_DT_CODES[idx % len(SEEDED_DT_CODES)]
        vendor = SEEDED_VENDORS[idx % len(SEEDED_VENDORS)]
        target = str(row.get("Target", "Normal"))
        thermal_max = float(row.get("Thermal_Max_Temp", 55.0))
        gas_lvl = float(row.get("Gas_Level", 10.0))
        thd = float(row.get("Harmonic_Distortion", 2.0))
        ia, ib, ic = float(row["Current_Phase_A"]), float(row["Current_Phase_B"]), float(row["Current_Phase_C"])
        avg_i = max((ia + ib + ic) / 3.0, 1.0)
        unbal = max(abs(ia - avg_i), abs(ib - avg_i), abs(ic - avg_i)) / avg_i * 100.0

        tags_desc = [str(row.get("Incident_Report", "")).strip()]
        if thermal_max >= 85.0:
            tags_desc.append(f"Oil overheating ({thermal_max:.1f}C), gasket tel tapak & terminal garam")
        if gas_lvl >= 50.0:
            tags_desc.append("Bushing sparking / DGA gas spike detected")
        if unbal >= 22.0:
            tags_desc.append(f"Severe phase unbalance ({unbal:.1f}%), R-Y-B overload")
        if thd >= 6.5:
            tags_desc.append("Neutral floating & high harmonic distortion")
        if target == "Normal" and len(tags_desc) == 1:
            tags_desc.append("Routine PM check OK, silica gel blue")

        is_fail = target in {"Transformer_Fault", "Thermal_Overload", "Short_Circuit"}
        ts = pd.to_datetime(row["Timestamp"]).tz_localize("UTC").isoformat()
        records.append(
            {
                "dt_code": dt_code,
                "logged_at": ts,
                "raw_work_note": " | ".join(tags_desc),
                "is_failure_event": str(is_fail).lower(),
                "vendor_code": vendor,
            }
        )

    for idx, row in gps_faults.head(150).iterrows():
        dt_code = SEEDED_DT_CODES[idx % len(SEEDED_DT_CODES)]
        vendor = SEEDED_VENDORS[idx % len(SEEDED_VENDORS)]
        ftype = str(row["Fault Type"])
        health = str(row["Component Health"])
        downtime = float(row["Down time (hrs)"])
        note = (
            f"GPS Field Fault: {ftype} ({row['Weather Condition']}), "
            f"Health={health}, Downtime={downtime}h"
        )
        if ftype in {"Transformer Failure", "Overheating"}:
            note += " - HT fuse uda & oil overheating observed"
        records.append(
            {
                "dt_code": dt_code,
                "logged_at": (datetime(2026, 10, 1, tzinfo=UTC) + timedelta(hours=idx * 4)).isoformat(),
                "raw_work_note": note,
                "is_failure_event": str(ftype in {"Transformer Failure", "Overheating"}).lower(),
                "vendor_code": vendor,
            }
        )

    out_path = PROCESSED_DIR / "phasor_maintenance_notes.csv"
    pd.DataFrame(records).to_csv(out_path, index=False)
    return out_path


def build_ml_feature_datasets() -> tuple[Path, Path]:
    """Prepare cleaned Smart Grid (48-feature) and 11 kV 3-phase fault datasets for LightGBM/SHAP."""
    sg = pd.read_csv(RAW_DIR / "smart_grid_transformer_faults" / "Smart_Grid_Transformer_Fault_Dataset.csv")
    sg["is_fault"] = (sg["fault_type"] != "Normal").astype(int)
    sg["thermal_delta_c"] = (sg["winding_temperature_c"] - sg["oil_temperature_c"]).round(3)
    sg_out = PROCESSED_DIR / "phasor_smart_grid_training_features.csv"
    sg.to_csv(sg_out, index=False)

    cls_df = pd.read_csv(RAW_DIR / "electrical_11kv_3phase_faults" / "classData.csv")
    cls_df["fault_code"] = (
        cls_df["G"].astype(str)
        + cls_df["C"].astype(str)
        + cls_df["B"].astype(str)
        + cls_df["A"].astype(str)
    )
    fault_map = {
        "0000": "Normal",
        "1001": "LG_Fault",
        "0110": "LL_Fault",
        "1011": "LLG_Fault",
        "0111": "LLL_Fault",
        "1111": "LLLG_Fault",
    }
    cls_df["fault_label"] = cls_df["fault_code"].map(fault_map).fillna("Other_Fault")
    i_abs = cls_df[["Ia", "Ib", "Ic"]].abs()
    i_avg = i_abs.mean(axis=1).clip(lower=1e-3)
    cls_df["phase_unbalance_pct"] = ((i_abs.sub(i_avg, axis=0).abs().max(axis=1) / i_avg) * 100.0).round(2)
    cls_out = PROCESSED_DIR / "phasor_11kv_3phase_faults.csv"
    cls_df.to_csv(cls_out, index=False)

    return sg_out, cls_out


def run_all_etl() -> dict[str, str]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    p1 = build_ettm1_timescale_telemetry()
    p2 = build_maintenance_notes_import()
    p3, p4 = build_ml_feature_datasets()
    return {
        "ettm1_telemetry": str(p1),
        "maintenance_notes": str(p2),
        "smart_grid_ml": str(p3),
        "electrical_11kv_faults": str(p4),
    }


if __name__ == "__main__":
    outputs = run_all_etl()
    for k, path in outputs.items():
        df = pd.read_csv(path)
        print(f"{k}: {path} -> shape={df.shape}, cols={list(df.columns)[:8]}")
