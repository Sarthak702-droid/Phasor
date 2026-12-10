"""
Phase-2 field inspection vision model (spec §4.4): YOLOv8-nano over lineman pole photos.

Interface is fixed now; it activates when `ultralytics` is installed and fine-tuned weights are placed at
VISION_WEIGHTS_PATH (default artifacts/models/yolov8n_phasor.pt). No public labelled dataset for these
four classes ships with the repo, so the model is intentionally *not* faked.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import get_settings, resolve_path

VISION_CLASSES = ("oil_leak_streak", "cracked_bushing", "pink_silica_gel", "rust_corrosion")
CLASS_TO_FAULT = {
    "oil_leak_streak": "OIL_LEAK",
    "cracked_bushing": "BUSHING_FAULT",
    "pink_silica_gel": "INSULATION_STRESS",
    "rust_corrosion": "THERMAL_OVERLOAD",
}


@dataclass
class Detection:
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    fault_category: str


class VisionNotActivated(RuntimeError):
    pass


def weights_path() -> Path:
    return resolve_path(os.environ.get("VISION_WEIGHTS_PATH", str(Path(get_settings().MODEL_ARTIFACT_DIR) / "yolov8n_phasor.pt")))


@lru_cache(maxsize=1)
def _model():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise VisionNotActivated("Install `ultralytics` to activate Phase-2 photo inspection") from exc
    path = weights_path()
    if not path.exists():
        raise VisionNotActivated(f"Fine-tuned YOLOv8-nano weights not found at {path}")
    return YOLO(str(path))


def detect(image_path: str | Path, min_confidence: float = 0.35) -> list[Detection]:
    result = _model().predict(str(image_path), conf=min_confidence, device="cpu", verbose=False)[0]
    names = result.names
    out = []
    for box in result.boxes:
        label = str(names[int(box.cls)])
        out.append(
            Detection(
                label=label,
                confidence=round(float(box.conf), 4),
                bbox_xyxy=tuple(round(float(v), 1) for v in box.xyxy[0].tolist()),
                fault_category=CLASS_TO_FAULT.get(label, "ROUTINE_OK"),
            )
        )
    return out
