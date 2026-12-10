"""Probability calibrators persisted inside risk bundles (kept in an importable module for pickling)."""

from __future__ import annotations

import numpy as np


class PlattCalibrator:
    """Smooth monotone calibration: p' = σ(a·logit(p) + b), fitted on out-of-fold predictions."""

    def __init__(self) -> None:
        self.a, self.b = 1.0, 0.0

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> PlattCalibrator:
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(self._logit(p).reshape(-1, 1), y, sample_weight=sample_weight)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * self._logit(p) + self.b)))
