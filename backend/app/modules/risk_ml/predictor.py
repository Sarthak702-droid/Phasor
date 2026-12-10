"""
P4.0/P5.0 inference: calibrated LightGBM risk, Cox PH hazard & days-to-failure, PyOD anomaly
flag and TreeSHAP top-5 glass-box explanations (spec §4.3).
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from app.modules.risk_ml.features import FEATURE_HUMAN_LABELS, format_feature_value
from app.modules.risk_ml.trainer import LATEST_BUNDLE, artifact_dir, cox_design

logger = logging.getLogger(__name__)

SHAP_TOP_K = 5


def risk_tier(score: float) -> str:
    """Spec tiers: 0–39 HEALTHY, 40–64 WATCH, 65–84 HIGH_RISK, 85–100 CRITICAL."""
    if score >= 85.0:
        return "CRITICAL"
    if score >= 65.0:
        return "HIGH_RISK"
    if score >= 40.0:
        return "WATCH"
    return "HEALTHY"


LEGACY_BAND = {"CRITICAL": "CRITICAL", "HIGH_RISK": "HIGH", "WATCH": "WATCH", "HEALTHY": "HEALTHY"}


@dataclass
class RiskResult:
    dt_id: str
    prob_30d: float
    prob_60d: float
    prob_90d: float
    risk_score: float
    risk_tier: str
    risk_band: str
    hazard_ratio: float
    estimated_days_to_failure: int
    anomaly_flag: bool
    anomaly_score: float
    shap_explanations: list[dict[str, Any]]
    feature_snapshot: dict[str, Any] = field(default_factory=dict)

    @property
    def top_driver(self) -> str | None:
        pos = [d for d in self.shap_explanations if d["impact"] > 0]
        return pos[0]["label"] if pos else None


class RiskPredictor:
    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.version: str = bundle["version"]
        self.features: list[str] = bundle["feature_columns"]
        self._explainer = shap.TreeExplainer(bundle["lgb_30d"])

    # ------------------------------------------------------------------ loading

    _lock = threading.Lock()
    _cached: tuple[float, RiskPredictor] | None = None

    @classmethod
    def bundle_exists(cls) -> bool:
        return (artifact_dir() / LATEST_BUNDLE).exists()

    @classmethod
    def load_latest(cls) -> RiskPredictor:
        path = artifact_dir() / LATEST_BUNDLE
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError as exc:
            raise RuntimeError("No trained risk bundle; run `python -m app.modules.risk_ml.trainer`") from exc
        with cls._lock:
            if cls._cached and cls._cached[0] == mtime:
                return cls._cached[1]
            inst = cls(joblib.load(path))
            cls._cached = (mtime, inst)
            logger.info("Loaded risk bundle %s", inst.version)
            return inst

    # ------------------------------------------------------------------ inference

    def _cox_outputs(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        h(t|X) = h0(t)·exp(βᵀX). Log partial hazard is clipped to the training range so the
        model never extrapolates beyond fleets it has seen; S(t|X) = S0(t)^HR.
        Returns hazard ratios, median days-to-failure and S at 30/60/90 days (shape n×3).
        """
        b = self.bundle
        cph = b["cox"]
        log_ph = np.log(np.asarray(cph.predict_partial_hazard(cox_design(b, X)), dtype=float))
        lo, hi = b.get("cox_log_ph_range", (-np.inf, np.inf))
        hr = np.exp(np.clip(log_ph, lo, hi))
        base = cph.baseline_survival_
        times = base.index.to_numpy(dtype=float)
        s0 = base.iloc[:, 0].to_numpy(dtype=float)

        def s0_at(t: float) -> float:
            i = int(np.searchsorted(times, t, side="right")) - 1
            return float(s0[i]) if i >= 0 else 1.0

        s0_30, s0_60, s0_90 = s0_at(30.0), s0_at(60.0), s0_at(90.0)
        surv = np.column_stack([s0_30**hr, s0_60**hr, s0_90**hr])
        days = np.empty(len(X))
        for i in range(len(X)):
            curve = s0**hr[i]
            below = np.flatnonzero(curve <= 0.5)
            if below.size:
                days[i] = times[below[0]]
                continue
            # Median beyond the 90-day horizon: extrapolate with the Weibull shape implied by H(30)→H(90).
            h30 = -math.log(max(surv[i, 0], 1e-12))
            h90 = -math.log(max(surv[i, 2], 1e-12))
            k = float(np.clip(math.log(h90 / h30) / math.log(3.0), 0.5, 3.0)) if h30 > 0 and h90 > h30 else 1.0
            days[i] = 90.0 * (math.log(2.0) / max(h90, 1e-9)) ** (1.0 / k)
        return hr, np.clip(days, 1.0, 1825.0), surv

    def _shap_top(self, X: pd.DataFrame) -> list[list[dict[str, Any]]]:
        sv = self._explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        out = []
        for i in range(len(X)):
            row = sv[i]
            total = float(np.abs(row).sum()) or 1.0
            order = np.argsort(-np.abs(row))[:SHAP_TOP_K]
            items = []
            for j in order:
                name = self.features[j]
                raw = X.iloc[i, j]
                raw_f = None if pd.isna(raw) else float(raw)
                impact = float(row[j])
                items.append(
                    {
                        "feature": name,
                        "label": FEATURE_HUMAN_LABELS.get(name, name),
                        "impact": round(impact, 4),
                        "value": format_feature_value(name, raw_f),
                        "raw_value": None if raw_f is None else round(raw_f, 4),
                        "direction": "increases_risk" if impact > 0 else "reduces_risk",
                        "contribution_pct": round(100.0 * abs(impact) / total, 1),
                        "shap_value": round(impact, 4),
                    }
                )
            out.append(items)
        return out

    def predict(self, df: pd.DataFrame) -> list[RiskResult]:
        if df.empty:
            return []
        b = self.bundle
        X = df[self.features].astype(float).reset_index(drop=True)
        p30 = b["cal_30d"].predict(b["lgb_30d"].predict_proba(X)[:, 1])
        p90 = np.maximum(b["cal_90d"].predict(b["lgb_90d"].predict_proba(X)[:, 1]), p30)
        hr, days, surv = self._cox_outputs(X)
        s30, s60, s90 = surv[:, 0], surv[:, 1], surv[:, 2]
        denom = s30 - s90
        frac = np.where(denom > 1e-9, (s30 - s60) / np.where(denom > 1e-9, denom, 1.0), 0.5)
        p60 = np.clip(p30 + (p90 - p30) * frac, p30, p90)

        Xi = b["imputer"].transform(X)
        iso = b["iforest"]
        raw_scores = iso.decision_function(Xi)
        flags = iso.predict(Xi).astype(bool)
        lo, hi = b["iforest_score_range"]
        anom = np.clip((raw_scores - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        shap_rows = self._shap_top(X)

        results = []
        for i in range(len(X)):
            score = round(float(p30[i]) * 100.0, 1)
            tier = risk_tier(score)
            snap = {c: (None if pd.isna(X.iloc[i][c]) else round(float(X.iloc[i][c]), 4)) for c in self.features}
            results.append(
                RiskResult(
                    dt_id=str(df.iloc[i]["dt_id"]),
                    prob_30d=round(float(p30[i]), 4),
                    prob_60d=round(float(p60[i]), 4),
                    prob_90d=round(float(p90[i]), 4),
                    risk_score=score,
                    risk_tier=tier,
                    risk_band=LEGACY_BAND[tier],
                    hazard_ratio=round(float(hr[i]), 4),
                    estimated_days_to_failure=int(round(float(days[i]))),
                    anomaly_flag=bool(flags[i]),
                    anomaly_score=round(float(anom[i]), 4),
                    shap_explanations=shap_rows[i],
                    feature_snapshot=snap,
                )
            )
        return results

    def predict_fault_signature(self, readings: dict[str, float]) -> dict[str, Any]:
        """Phase-2 IoT acoustic/vibration/thermal snapshot -> Smart Grid 6-class fault signature."""
        sig = self.bundle.get("fault_signature") or {}
        model = sig.get("model")
        if model is None:
            raise RuntimeError("Fault-signature classifier not available in this bundle")
        row = {k: readings.get(k, np.nan) for k in sig["feature_names"]}
        if "thermal_delta_c" in row and not np.isfinite(row.get("thermal_delta_c", np.nan)):
            w, o = readings.get("winding_temperature_c"), readings.get("oil_temperature_c")
            row["thermal_delta_c"] = (w - o) if (w is not None and o is not None) else np.nan
        proba = model.predict_proba(pd.DataFrame([row], columns=sig["feature_names"]))[0]
        ranked = sorted(zip(model.classes_, proba), key=lambda t: -t[1])
        return {
            "predicted_fault": str(ranked[0][0]),
            "confidence": round(float(ranked[0][1]), 4),
            "probabilities": {str(c): round(float(p), 4) for c, p in ranked},
            "missing_inputs": [k for k, v in row.items() if not np.isfinite(v)],
        }
