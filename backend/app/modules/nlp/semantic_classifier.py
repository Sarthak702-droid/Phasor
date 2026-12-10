"""
Stage 2 semantic fault classifier: logistic regression head over sentence embeddings.

Training corpus:
  * Real labelled incident reports from the Kaggle IoT Relay Fault Monitoring dataset
    (`text_dataset.csv`, column `Incident_Report`), mapped onto the PHASOR taxonomy.
  * Every Stage-1 lexicon phrase, embedded in Hinglish/English carrier sentences.
  * Keyword-free paraphrases, so Stage 2 adds recall where Stage 1 has no rule.
"""

from __future__ import annotations

import logging
import random
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.config import get_settings, resolve_path
from app.core.artifacts import atomic_joblib_dump
from app.modules.nlp.embedder import get_embedder
from app.modules.nlp.ruler import _all_patterns
from app.modules.nlp.taxonomy import FINE_TO_SPEC

logger = logging.getLogger(__name__)
settings = get_settings()

ARTIFACT_NAME = "nlp_semantic_classifier.joblib"

# Kaggle IoT-relay incident labels -> PHASOR taxonomy. Grid-level events that do not
# describe the distribution transformer itself (sag, frequency, generic DT fault) are excluded.
RELAY_TARGET_MAP: dict[str, str] = {
    "Normal": "ROUTINE_OK",
    "Thermal_Overload": "THERMAL_OVERLOAD",
    "Overcurrent_Fault": "FUSE_TRIP",
    "Relay_Misoperation": "FUSE_TRIP",
    "Ground_Fault": "INSULATION_STRESS",
    "Voltage_Swell": "INSULATION_STRESS",
}

PARAPHRASES: dict[str, list[str]] = {
    "OIL_LEAK": [
        "tank ke neeche kaala geela daag hai",
        "drain valve se boondein gir rahi hain",
        "oil stain spreading on plinth below tank",
        "conservator glass empty, level not visible",
        "radiator fin joint wet and dirty",
        "tel ki boond zameen par gir rahi",
        "dielectric fluid seeping from welded seam",
        "gasket se rissav ho raha hai",
        "tank surface oily with dust sticking",
        "level gauge showing minimum mark",
    ],
    "BUSHING_FAULT": [
        "porcelain insulator chipped on HV side",
        "flash marks seen on HV insulator",
        "insulator pe kaala nishaan aur crack",
        "arc tracking visible on LV stud",
        "HV terminal porcelain broken by stone",
        "crackling noise near top terminal at night",
        "carbon tracking on insulator skirt",
        "insulator sheds damaged and dirty",
        "chamak dikhi HV terminal pe raat ko",
        "LV stud loose with burn marks",
    ],
    "THERMAL_OVERLOAD": [
        "transformer bahut garam ho raha hai",
        "tank too hot to touch in afternoon",
        "paint discoloured from heat",
        "load bahut zyada, naye connection jud gaye",
        "smell of burning varnish near tank",
        "LT cable lug blackened due to heat",
        "evening peak par supply baar baar jaati hai",
        "consumers complaining of low voltage at peak",
        "one phase carrying far more current than others",
        "clamp meter reading above rated current",
    ],
    "INSULATION_STRESS": [
        "breather crystals turned pink",
        "water entering through cracked gasket",
        "megger test value very low",
        "earth pit dry, resistance high",
        "moisture droplets inside breather cup",
        "earth leakage relay operating often",
        "body touching shows current leakage",
        "oil BDV test failed below limit",
        "paani andar ja raha hai baarish mein",
        "earth wire cut and missing",
    ],
    "FUSE_TRIP": [
        "supply gayi raat ko, fuse replace kiya",
        "LT side MCCB tripped twice today",
        "dropout fuse operated during storm",
        "HG fuse wire melted, renewed",
        "feeder breaker tripped and reclosed",
        "rewired fuse carrier after outage",
        "protection operated, no visible damage",
        "fuse link replaced third time this week",
        "light chali gayi, fuse dekha toh jal gaya",
        "outage restored after replacing fuse element",
    ],
    "ROUTINE_OK": [
        "all parameters normal",
        "sab theek hai, koi dikkat nahi",
        "preventive maintenance done, no issue",
        "inspection completed, transformer healthy",
        "oil level normal and breather fine",
        "visual check satisfactory",
        "readings within limits",
        "monthly patrol done, nothing abnormal",
        "earthing tested fine",
        "cleaned and tightened, working normally",
    ],
}

_CARRIERS = [
    "{p}",
    "{p} ho raha hai",
    "{p} observed at site",
    "site visit: {p}",
    "{p} dekha gaya",
    "lineman report - {p}",
    "{p} since morning",
    "raat ko {p}",
]


def _relay_dataset_rows() -> list[tuple[str, str]]:
    path = resolve_path(settings.DATA_DIR) / "raw" / "iot_relay_fault_monitoring" / "text_dataset.csv"
    if not path.exists():
        logger.warning("IoT relay text dataset missing at %s; training without it", path)
        return []
    df = pd.read_csv(path, usecols=["Incident_Report", "Target"])
    df = df[df["Target"].isin(RELAY_TARGET_MAP)]
    # Deduplicate: the dataset repeats a few templates thousands of times.
    df = df.drop_duplicates(subset=["Incident_Report", "Target"])
    return [(str(r.Incident_Report), RELAY_TARGET_MAP[str(r.Target)]) for r in df.itertuples()]


def build_training_corpus(seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[tuple[str, str, str]] = [(t, y, "kaggle_iot_relay") for t, y in _relay_dataset_rows()]
    for phrase, fine, _w, _label in _all_patterns():
        spec = FINE_TO_SPEC.get(fine, "ROUTINE_OK")
        for carrier in rng.sample(_CARRIERS, 2):
            rows.append((carrier.format(p=phrase), spec, "lexicon"))
    for spec, items in PARAPHRASES.items():
        for p in items:
            rows.append((p, spec, "paraphrase"))
            rows.append((rng.choice(_CARRIERS[1:]).format(p=p), spec, "paraphrase"))
    return pd.DataFrame(rows, columns=["text", "label", "source"]).drop_duplicates("text")


@dataclass
class SemanticPrediction:
    category: str
    confidence: float
    probabilities: dict[str, float]


class SemanticFaultClassifier:
    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.clf: LogisticRegression = bundle["clf"]
        self.labels: list[str] = list(self.clf.classes_)

    @property
    def metrics(self) -> dict[str, Any]:
        return self.bundle.get("metrics", {})

    @classmethod
    def train(cls) -> SemanticFaultClassifier:
        embedder = get_embedder()
        corpus = build_training_corpus()
        X = embedder.encode(corpus["text"].tolist())
        y = corpus["label"].to_numpy()
        clf = LogisticRegression(max_iter=3000, C=32.0, class_weight="balanced")
        n_splits = int(min(5, pd.Series(y).value_counts().min()))
        metrics: dict[str, Any] = {"n_samples": int(len(y)), "class_counts": pd.Series(y).value_counts().to_dict()}
        if n_splits >= 2:
            cv_pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(n_splits, shuffle=True, random_state=7))
            metrics["cv_accuracy"] = round(float(accuracy_score(y, cv_pred)), 4)
            metrics["cv_macro_f1"] = round(float(f1_score(y, cv_pred, average="macro")), 4)
        clf.fit(X, y)
        bundle = {
            "clf": clf,
            "embed_model": embedder.model_name,
            "trained_at": datetime.now(UTC).isoformat(),
            "metrics": metrics,
        }
        path = resolve_path(settings.MODEL_ARTIFACT_DIR) / ARTIFACT_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_joblib_dump(bundle, path)
        logger.info("Trained NLP semantic classifier on %d samples: %s", len(y), metrics)
        return cls(bundle)

    @classmethod
    def load_or_train(cls) -> SemanticFaultClassifier:
        path = resolve_path(settings.MODEL_ARTIFACT_DIR) / ARTIFACT_NAME
        if path.exists():
            try:
                bundle = joblib.load(path)
                if bundle.get("embed_model") == get_embedder().model_name:
                    return cls(bundle)
            except Exception as exc:
                logger.warning("Could not load %s (%s); retraining", path, exc)
        return cls.train()

    def predict(self, texts: list[str]) -> list[SemanticPrediction]:
        if not texts:
            return []
        probs = self.clf.predict_proba(get_embedder().encode(texts))
        out = []
        for row in probs:
            i = int(np.argmax(row))
            out.append(
                SemanticPrediction(
                    category=self.labels[i],
                    confidence=float(row[i]),
                    probabilities={lab: round(float(p), 4) for lab, p in zip(self.labels, row)},
                )
            )
        return out


_clf_lock = threading.Lock()
_clf: SemanticFaultClassifier | None = None


def get_semantic_classifier() -> SemanticFaultClassifier:
    global _clf
    if _clf is None:
        with _clf_lock:
            if _clf is None:
                _clf = SemanticFaultClassifier.load_or_train()
    return _clf


def reset_semantic_classifier() -> None:
    global _clf
    _clf = None
