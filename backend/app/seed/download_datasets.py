"""Reproducible downloader for all 6 public transformer & grid datasets into `data/raw/`."""

from pathlib import Path
import shutil

from datasets import load_dataset
import httpx
import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

KAGGLE_DATASETS: dict[str, str] = {
    "smart_grid_transformer_faults": "programmer3/transformer-fault-dataset",
    "iot_relay_fault_monitoring": "colabsss/iot-relay-fault-monitoring-dataset",
    "power_system_faults_gps": "ziya07/power-system-faults-dataset",
    "electrical_11kv_3phase_faults": "esathyaprakash/electrical-fault-detection-and-classification",
}


def download_all(*, include_kaggle_images: bool = False) -> dict[str, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}

    # 1. Hugging Face ETTm1 & GitHub ETTh1 (Zero login)
    ettm1_path = RAW_DIR / "ettm1_transformer.csv"
    try:
        df_m1 = load_dataset("dunzane/time-series-dataset", "ETTm1", split="train").to_pandas()
        df_m1.to_csv(ettm1_path, index=False)
        results["ettm1"] = f"OK ({len(df_m1)} rows) -> {ettm1_path}"
    except Exception:
        r = httpx.get(
            "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
            timeout=30,
        )
        r.raise_for_status()
        ettm1_path.write_bytes(r.content)
        results["ettm1"] = f"OK (GitHub fallback) -> {ettm1_path}"

    etth1_path = RAW_DIR / "etth1_transformer.csv"
    r_h1 = httpx.get(
        "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        timeout=30,
    )
    r_h1.raise_for_status()
    etth1_path.write_bytes(r_h1.content)
    results["etth1"] = f"OK ({len(r_h1.content)} bytes) -> {etth1_path}"

    # 2-5. Kaggle Public Datasets (via kagglehub, no login needed for public datasets)
    for folder, slug in KAGGLE_DATASETS.items():
        src = Path(kagglehub.dataset_download(slug))
        dst = RAW_DIR / folder
        dst.mkdir(parents=True, exist_ok=True)
        copied = 0
        for file_path in src.rglob("*"):
            if not file_path.is_file():
                continue
            if not include_kaggle_images and file_path.suffix.lower() not in {".csv", ".json", ".txt", ".parquet"}:
                continue
            shutil.copy2(file_path, dst / file_path.name)
            copied += 1
        results[folder] = f"OK ({copied} files) -> {dst}"

    # 6. Open-Meteo Historical Weather API (Bhubaneswar, Odisha: 20.3055, 85.8315)
    weather_path = RAW_DIR / "open_meteo_bhubaneswar_hourly.csv"
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=20.3055&longitude=85.8315"
        "&start_date=2025-01-01&end_date=2026-12-01"
        "&hourly=temperature_2m,relative_humidity_2m,rain,apparent_temperature"
        "&timezone=Asia%2FKolkata&format=csv"
    )
    rw = httpx.get(url, timeout=30)
    rw.raise_for_status()
    weather_path.write_bytes(rw.content)
    results["open_meteo_bhubaneswar"] = f"OK ({len(rw.content)} bytes) -> {weather_path}"

    return results


if __name__ == "__main__":
    summary = download_all()
    for k, v in summary.items():
        print(f"{k}: {v}")
