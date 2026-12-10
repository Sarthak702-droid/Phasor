"""
P4.0 training: LightGBM risk heads, lifelines Cox PH survival, PyOD Isolation Forest,
plus dataset-grounded auxiliary models and an honest hold-out benchmark.

Run: `python -m app.modules.risk_ml.trainer`  (also triggered by the weekly retrain job).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from pyod.models.iforest import IForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings, resolve_path
from app.core.artifacts import atomic_joblib_dump
from app.modules.risk_ml.calibration import PlattCalibrator
from app.modules.risk_ml.features import FEATURE_COLUMNS
from app.modules.risk_ml.physics import three_phase_unbalance_index
from app.modules.risk_ml.training_data import simulate_training_fleet

logger = logging.getLogger(__name__)
settings = get_settings()

MODEL_FAMILY = "phasor-risk-v2"
LATEST_BUNDLE = "risk_bundle_latest.joblib"
MODEL_CARD = "model_card.json"
GROUND_TRUTH_WEIGHT = 5.0

COX_FEATURES: list[str] = [
    "aging_factor_30d",
    "overload_hrs_85_30d",
    "unbalance_idx_p95_30d",
    "thermal_residual_c_7d",
    "nlp_severity_max_90d",
    "repeat_symptom_count_30d",
    "oil_leak_signals_60d",
    "age_years",
    "vendor_repeat_failures",
    "days_since_last_pm",
]

COX_LOG_FEATURES: set[str] = {
    "aging_factor_30d",
    "overload_hrs_85_30d",
    "repeat_symptom_count_30d",
    "oil_leak_signals_60d",
    "vendor_repeat_failures",
    "days_since_last_pm",
}
COX_Z_CLIP = 4.0


def cox_raw(X: pd.DataFrame) -> pd.DataFrame:
    out = X[COX_FEATURES].astype(float).copy()
    for c in COX_LOG_FEATURES:
        out[c] = np.log1p(out[c].clip(lower=0))
    return out


def cox_design(bundle: dict[str, Any], X: pd.DataFrame) -> pd.DataFrame:
    """Shared train/serve Cox covariates: log1p(skewed) -> median impute -> z-score -> clip ±4σ."""
    z = bundle["cox_scaler"].transform(bundle["cox_imputer"].transform(cox_raw(X)))
    return pd.DataFrame(np.clip(z, -COX_Z_CLIP, COX_Z_CLIP), columns=COX_FEATURES, index=X.index)


LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 350,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 25,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
}


def artifact_dir() -> Path:
    d = resolve_path(settings.MODEL_ARTIFACT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- ground truth


def load_ground_truth(sync_db: Session | None) -> pd.DataFrame:
    """Closed-loop field labels with the feature snapshot the model saw at prediction time."""
    if sync_db is None:
        return pd.DataFrame()
    rows = sync_db.execute(
        text(
            """
            SELECT h.label_id, h.label, h.feature_snapshot, h.verified_at, rp.scored_at
            FROM dt_fault_history h
            LEFT JOIN risk_predictions rp ON rp.prediction_id = h.prediction_id
            WHERE h.feature_snapshot <> '{}'::jsonb
            """
        )
    ).mappings().all()
    recs = []
    for r in rows:
        snap = r["feature_snapshot"] or {}
        if not any(c in snap for c in FEATURE_COLUMNS):
            continue
        days = 30.0
        if r["scored_at"] is not None:
            days = float(np.clip((r["verified_at"] - r["scored_at"]).total_seconds() / 86400.0, 0.5, 90.0))
        rec = {c: _to_float(snap.get(c)) for c in FEATURE_COLUMNS}
        lab = int(r["label"])
        rec.update({"y_30d": lab, "y_90d": lab, "duration_days": days, "event": lab, "label_id": str(r["label_id"])})
        recs.append(rec)
    return pd.DataFrame(recs)


def _to_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------- metrics helpers


def _recall_at_k(y: np.ndarray, score: np.ndarray, frac: float) -> float:
    k = max(1, int(round(frac * len(y))))
    pos = max(1, int(y.sum()))
    return float(y[np.argsort(-score)[:k]].sum()) / pos


def _lift_curve(y: np.ndarray, score: np.ndarray, age: np.ndarray) -> list[dict[str, float]]:
    out = []
    pos = max(1, int(y.sum()))
    o_m, o_a = np.argsort(-score), np.argsort(-age)
    for pct in range(10, 101, 10):
        k = max(1, int(round(pct / 100.0 * len(y))))
        pr = float(y[o_m[:k]].sum()) / pos
        ar = float(y[o_a[:k]].sum()) / pos
        out.append(
            {
                "top_pct": pct,
                "phasor_cum_recall": round(pr, 4),
                "age_baseline_cum_recall": round(ar, 4),
                "lift": round(pr / (pct / 100.0), 2),
            }
        )
    return out


def _threshold_rule(X: pd.DataFrame) -> np.ndarray:
    """Typical DISCOM static rule: overloaded, or hot oil, or a severe lineman note."""
    return (
        (X["load_max_30d"].fillna(0) >= 100.0)
        | (X["oil_temp_max_c_30d"].fillna(0) >= 95.0)
        | (X["nlp_severity_max_90d"].fillna(0) >= 0.85)
    ).to_numpy()


def _false_alarm_comparison(y: np.ndarray, prob: np.ndarray, rule: np.ndarray) -> dict[str, float]:
    rule_tp = int((rule & (y == 1)).sum())
    rule_fp = int((rule & (y == 0)).sum())
    rule_recall = rule_tp / max(1, int(y.sum()))
    order = np.argsort(-prob)
    cum_tp = np.cumsum(y[order])
    need = int(np.ceil(rule_recall * y.sum()))
    k = int(np.searchsorted(cum_tp, max(need, 1))) + 1
    model_fp = int(k - cum_tp[min(k, len(cum_tp)) - 1])
    return {
        "rule_recall": round(rule_recall, 4),
        "rule_false_alarms": rule_fp,
        "model_false_alarms_at_same_recall": model_fp,
        "false_alarm_reduction_pct": round(100.0 * (1 - model_fp / rule_fp), 1) if rule_fp else 0.0,
    }


# --------------------------------------------------------------------------- dataset-grounded auxiliaries


def train_fault_signature_classifier() -> dict[str, Any]:
    """Kaggle Smart Grid Transformer Faults: 6-class fault signature (Phase-2 acoustic/vibration IoT)."""
    path = resolve_path(settings.DATA_DIR) / "raw" / "smart_grid_transformer_faults" / "Smart_Grid_Transformer_Fault_Dataset.csv"
    if not path.exists():
        return {"available": False}
    df = pd.read_csv(path)
    y = df.pop("fault_type")
    df["thermal_delta_c"] = df["winding_temperature_c"] - df["oil_temperature_c"]
    Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    is_fault_true = (yte != "Normal").to_numpy().astype(int)
    normal_idx = list(clf.classes_).index("Normal")
    metrics = {
        "dataset": "Kaggle Smart Grid Transformer Faults",
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
        "binary_fault_auc": round(float(roc_auc_score(is_fault_true, 1.0 - proba[:, normal_idx])), 4),
    }
    try:
        from imblearn.ensemble import RUSBoostClassifier

        rus = RUSBoostClassifier(n_estimators=200, random_state=42)
        rus.fit(Xtr, (ytr != "Normal").astype(int))
        metrics["rusboost_binary_fault_auc"] = round(float(roc_auc_score(is_fault_true, rus.predict_proba(Xte)[:, 1])), 4)
    except Exception as exc:  # pragma: no cover
        logger.warning("RUSBoost benchmark skipped: %s", exc)
    return {"available": True, "model": clf, "feature_names": list(df.columns), "metrics": metrics}


def calibrate_unbalance_threshold() -> dict[str, Any]:
    """Kaggle 11 kV delta-star fault simulation: Youden-optimal unbalance index separating faults from normal."""
    path = resolve_path(settings.DATA_DIR) / "raw" / "electrical_11kv_3phase_faults" / "classData.csv"
    if not path.exists():
        return {"available": False}
    df = pd.read_csv(path)
    idx = three_phase_unbalance_index(df["Ia"].to_numpy(), df["Ib"].to_numpy(), df["Ic"].to_numpy())
    is_fault = ((df[["G", "C", "B", "A"]].sum(axis=1)) > 0).to_numpy().astype(int)
    grid = np.quantile(idx, np.linspace(0.01, 0.99, 197))
    best = max(grid, key=lambda t: ((idx >= t) & (is_fault == 1)).sum() / max(1, is_fault.sum())
               - ((idx >= t) & (is_fault == 0)).sum() / max(1, (1 - is_fault).sum()))
    return {
        "available": True,
        "dataset": "Kaggle 11kV/0.4kV Delta-Star Fault Simulation",
        "fault_unbalance_threshold": round(float(best), 4),
        "auc": round(float(roc_auc_score(is_fault, idx)), 4),
        "normal_p95_index": round(float(np.percentile(idx[is_fault == 0], 95)), 4),
    }


def weather_fault_multipliers() -> dict[str, Any]:
    """Kaggle Power System Faults: relative transformer-failure/overheating rate per weather condition."""
    path = resolve_path(settings.DATA_DIR) / "raw" / "power_system_faults_gps" / "fault_data.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    dt_fault = df["Fault Type"].isin(["Transformer Failure", "Overheating"])
    base = float(dt_fault.mean()) or 1.0
    rates = df.assign(f=dt_fault).groupby("Weather Condition")["f"].mean() / base
    return {str(k): round(float(v), 3) for k, v in rates.items()}


# --------------------------------------------------------------------------- main training


def train_all(sync_db: Session | None = None, fleet_size: int | None = None) -> dict[str, Any]:
    started = datetime.now(UTC)
    fleet = simulate_training_fleet(fleet_size)
    X_all = fleet.features.copy()
    L_all = fleet.labels.copy()
    weights = np.ones(len(X_all))
    source = np.array(["simulated"] * len(X_all), dtype=object)

    gt = load_ground_truth(sync_db)
    gt_ids: list[str] = []
    if len(gt):
        gt_ids = gt["label_id"].tolist()
        X_all = pd.concat([X_all, gt[FEATURE_COLUMNS]], ignore_index=True)
        L_all = pd.concat([L_all, gt[["y_30d", "y_90d", "duration_days", "event"]].assign(y_60d=gt["y_30d"])], ignore_index=True)
        weights = np.concatenate([weights, np.full(len(gt), GROUND_TRUTH_WEIGHT)])
        source = np.concatenate([source, np.array(["field_ground_truth"] * len(gt), dtype=object)])

    idx_tr, idx_te = train_test_split(
        np.arange(len(X_all)), test_size=0.2, stratify=L_all["y_30d"], random_state=7
    )
    Xtr, Xte = X_all.iloc[idx_tr], X_all.iloc[idx_te]
    Ltr, Lte = L_all.iloc[idx_tr], L_all.iloc[idx_te]
    wtr = weights[idx_tr]

    # ---- LightGBM risk heads (30d primary, 90d secondary) + isotonic calibration from OOF ----
    heads: dict[str, Any] = {}
    calibrators: dict[str, PlattCalibrator] = {}
    holdout: dict[str, Any] = {}
    for h in ("30d", "90d"):
        y_tr = Ltr[f"y_{h}"].to_numpy()
        model = lgb.LGBMClassifier(**LGB_PARAMS)
        oof = cross_val_predict(
            lgb.LGBMClassifier(**LGB_PARAMS), Xtr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=7),
            method="predict_proba", params={"sample_weight": wtr},
        )[:, 1]
        iso = PlattCalibrator().fit(oof, y_tr, sample_weight=wtr)
        model.fit(Xtr, y_tr, sample_weight=wtr)
        heads[h], calibrators[h] = model, iso
        y_te = Lte[f"y_{h}"].to_numpy()
        p_te = iso.predict(model.predict_proba(Xte)[:, 1])
        holdout[h] = {
            "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
            "brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "positive_rate": round(float(y_te.mean()), 4),
        }

    y30_te = Lte["y_30d"].to_numpy()
    p30_te = calibrators["30d"].predict(heads["30d"].predict_proba(Xte)[:, 1])
    age_te = Xte["age_years"].to_numpy()
    recall10 = _recall_at_k(y30_te, p30_te, 0.10)
    age_recall10 = _recall_at_k(y30_te, age_te, 0.10)
    sim_mask = idx_te < len(fleet.meta)
    oracle_auc = (
        float(roc_auc_score(y30_te[sim_mask], fleet.meta["true_p30"].to_numpy()[idx_te[sim_mask]]))
        if len(np.unique(y30_te[sim_mask])) > 1
        else None
    )

    # ---- RUSBoost comparison (spec: severe class-imbalance option) ----
    imputer = SimpleImputer(strategy="median").fit(Xtr)
    rus_auc = None
    try:
        from imblearn.ensemble import RUSBoostClassifier

        rus = RUSBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=42)
        rus.fit(imputer.transform(Xtr), Ltr["y_30d"])
        rus_auc = round(float(roc_auc_score(y30_te, rus.predict_proba(imputer.transform(Xte))[:, 1])), 4)
    except Exception as exc:  # pragma: no cover
        logger.warning("RUSBoost benchmark skipped: %s", exc)

    # ---- Cox proportional hazards (right-censored at 90d) ----
    cox_imp = SimpleImputer(strategy="median").fit(cox_raw(Xtr))
    cox_scaler = StandardScaler().fit(cox_imp.transform(cox_raw(Xtr)))
    cox_parts = {"cox_imputer": cox_imp, "cox_scaler": cox_scaler}

    def cox_frame(X: pd.DataFrame) -> pd.DataFrame:
        return cox_design(cox_parts, X)

    cox_df = cox_frame(Xtr).assign(duration_days=Ltr["duration_days"].to_numpy(), event=Ltr["event"].to_numpy(), w=wtr)
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(cox_df, duration_col="duration_days", event_col="event", weights_col="w", robust=True)
    cte = cox_frame(Xte)
    c_index = float(concordance_index(Lte["duration_days"], -cph.predict_partial_hazard(cte), Lte["event"]))
    train_log_ph = np.log(np.asarray(cph.predict_partial_hazard(cox_frame(Xtr)), dtype=float))
    log_ph_range = (float(np.percentile(train_log_ph, 0.5)), float(np.percentile(train_log_ph, 99.5)))

    # ---- PyOD Isolation Forest (unsupervised zero-day drift) ----
    iforest = IForest(n_estimators=300, contamination=0.05, random_state=42)
    iforest.fit(imputer.transform(Xtr))
    train_scores = iforest.decision_scores_
    score_lo, score_hi = float(np.percentile(train_scores, 1)), float(np.percentile(train_scores, 99))
    te_flags = iforest.predict(imputer.transform(Xte))
    anomaly_lift = float(y30_te[te_flags == 1].mean() / max(y30_te.mean(), 1e-6)) if te_flags.sum() else 0.0

    # ---- Auxiliary dataset-grounded models ----
    signature = train_fault_signature_classifier()
    unb = calibrate_unbalance_threshold()
    wx = weather_fault_multipliers()

    version = f"{MODEL_FAMILY}-{started.strftime('%Y%m%d%H%M%S')}"
    fa = _false_alarm_comparison(y30_te, p30_te, _threshold_rule(Xte))
    metrics: dict[str, Any] = {
        "model_version": version,
        "trained_at": started.isoformat(),
        "training_rows": int(len(Xtr)),
        "holdout_rows": int(len(Xte)),
        "simulated_rows": int((source == "simulated").sum()),
        "field_ground_truth_rows": int((source == "field_ground_truth").sum()),
        "failure_events_30d": int(L_all["y_30d"].sum()),
        "censored_ratio_90d": round(1.0 - float(L_all["event"].mean()), 4),
        "holdout_30d": holdout["30d"],
        "holdout_90d": holdout["90d"],
        "oracle_true_hazard_auc_30d": round(oracle_auc, 4) if oracle_auc else None,
        "rusboost_auc_30d": rus_auc,
        "recall_at_top_10_pct": round(recall10, 4),
        "baseline_age_recall_at_10_pct": round(age_recall10, 4),
        "lift_at_10_pct": round(recall10 / 0.10, 2),
        "lift_vs_age_baseline_at_10_pct": round(recall10 / max(age_recall10, 1e-3), 2),
        "threshold_rule_comparison": fa,
        "lift_curve": _lift_curve(y30_te, p30_te, age_te),
        "cox_concordance_index_holdout": round(c_index, 4),
        "cox_coefficients": {k: round(float(v), 4) for k, v in cph.params_.items()},
        "iforest_contamination": 0.05,
        "iforest_failure_rate_lift_in_flagged": round(anomaly_lift, 2),
        "fault_signature_classifier": signature.get("metrics", {"available": False}),
        "unbalance_threshold_calibration": unb,
        "weather_fault_multipliers": wx,
        "feature_count": len(FEATURE_COLUMNS),
        "top_features_by_gain": _top_gain(heads["30d"]),
    }

    bundle = {
        "version": version,
        "feature_columns": FEATURE_COLUMNS,
        "lgb_30d": heads["30d"],
        "lgb_90d": heads["90d"],
        "cal_30d": calibrators["30d"],
        "cal_90d": calibrators["90d"],
        "imputer": imputer,
        "cox": cph,
        "cox_features": COX_FEATURES,
        "cox_imputer": cox_imp,
        "cox_scaler": cox_scaler,
        "cox_log_ph_range": log_ph_range,
        "iforest": iforest,
        "iforest_score_range": (score_lo, score_hi),
        "fault_signature": {k: v for k, v in signature.items() if k != "metrics"},
        "unbalance_threshold": unb.get("fault_unbalance_threshold"),
        "weather_fault_multipliers": wx,
        "metrics": metrics,
        "ground_truth_label_ids": gt_ids,
    }
    d = artifact_dir()
    path = d / f"{version}.joblib"
    atomic_joblib_dump(bundle, path, compress=3)
    atomic_joblib_dump(bundle, d / LATEST_BUNDLE, compress=3)
    metrics["artifact_path"] = str(path)
    (d / MODEL_CARD).write_text(json.dumps(metrics, indent=2, default=str))

    if sync_db is not None:
        _register_run(sync_db, metrics, gt_ids)
    logger.info("Trained %s: AUC30=%.3f c-index=%.3f", version, holdout["30d"]["roc_auc"], c_index)
    return metrics


def _top_gain(model: lgb.LGBMClassifier, k: int = 12) -> list[dict[str, Any]]:
    gain = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(-gain)[:k]
    total = float(gain.sum()) or 1.0
    return [{"feature": FEATURE_COLUMNS[i], "gain_pct": round(100 * float(gain[i]) / total, 2)} for i in order]


def _register_run(sync_db: Session, metrics: dict[str, Any], gt_ids: list[str]) -> None:
    from app.db.models import ModelRegistryRun

    sync_db.add(
        ModelRegistryRun(
            run_id=uuid.uuid4(),
            model_version=metrics["model_version"],
            sample_count=metrics["training_rows"] + metrics["holdout_rows"],
            failure_events_count=metrics["failure_events_30d"],
            censored_ratio=metrics["censored_ratio_90d"],
            recall_at_top_10_pct=metrics["recall_at_top_10_pct"],
            baseline_age_recall_at_10_pct=metrics["baseline_age_recall_at_10_pct"],
            lift_at_10_pct=metrics["lift_at_10_pct"],
            concordance_index=metrics["cox_concordance_index_holdout"],
            roc_auc_30d=metrics["holdout_30d"]["roc_auc"],
            metrics_json=json.loads(json.dumps(metrics, default=str)),
            artifact_path=metrics.get("artifact_path"),
        )
    )
    if gt_ids:
        sync_db.execute(
            text("UPDATE dt_fault_history SET consumed_by_model_version = :v WHERE label_id = ANY(CAST(:ids AS uuid[]))"),
            {"v": metrics["model_version"], "ids": gt_ids},
        )
    sync_db.commit()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from app.db.session import SyncSessionLocal

    with SyncSessionLocal() as db:
        m = train_all(db)
    print(json.dumps({k: v for k, v in m.items() if k not in {"lift_curve", "cox_coefficients"}}, indent=2, default=str))
