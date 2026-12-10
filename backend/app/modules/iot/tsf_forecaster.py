"""
Phase-2 multivariate oil-temperature forecaster (spec §4.4).

Interface: `forecast(history) -> ForecastResult` with a 24–72 h `predicted_oil_temp_c` trajectory and
`thermal_breach_eta_hours`. The MVP ships `SeasonalRidgeForecaster`, a fast CPU baseline fitted per
transformer on its own hourly history (daily seasonality + load lags). `PatchTSTForecaster` is the
Phase-2 deep model (neuralforecast) activated with TSF_MODEL=patchtst once ESP32 15-min streams exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

DEFAULT_BREACH_C = 95.0
MIN_HISTORY_HOURS = 72


@dataclass
class ForecastResult:
    model: str
    horizon_hours: int
    timestamps: list[str]
    predicted_oil_temp_c: list[float]
    thermal_breach_threshold_c: float
    thermal_breach_eta_hours: float | None
    history_hours_used: int


class OilTempForecaster(Protocol):
    name: str

    def forecast(self, history: pd.DataFrame, horizon_hours: int = 72, breach_c: float = DEFAULT_BREACH_C) -> ForecastResult: ...


def to_hourly(history: pd.DataFrame) -> pd.DataFrame:
    """history: ts, oil_temp_c, load_pct[, ambient_temp_c] at any cadence -> gap-filled hourly frame."""
    h = history.dropna(subset=["oil_temp_c"]).set_index("ts").sort_index()
    cols = [c for c in ("oil_temp_c", "load_pct", "ambient_temp_c") if c in h]
    hourly = h[cols].resample("1h").mean().interpolate(limit=6).dropna(subset=["oil_temp_c"])
    return hourly


class SeasonalRidgeForecaster:
    """oil(t) ≈ f(oil(t-24), oil(t-48), load(t-24), 24h mean, hour-of-day); rolled forward day by day."""

    name = "seasonal-ridge-baseline"

    def forecast(self, history: pd.DataFrame, horizon_hours: int = 72, breach_c: float = DEFAULT_BREACH_C) -> ForecastResult:
        hourly = to_hourly(history)
        if len(hourly) < MIN_HISTORY_HOURS:
            raise ValueError(f"Need at least {MIN_HISTORY_HOURS} h of oil-temperature history, got {len(hourly)} h")
        oil = hourly["oil_temp_c"].to_numpy(dtype=float)
        load = hourly["load_pct"].to_numpy(dtype=float) if "load_pct" in hourly else np.zeros(len(oil))
        hours = hourly.index.hour.to_numpy()

        def design(o: np.ndarray, ld: np.ndarray, hr: np.ndarray, t: int) -> np.ndarray:
            onehot = np.zeros(24)
            onehot[hr[t] if t < len(hr) else (hr[-1] + t - len(hr) + 1) % 24] = 1.0
            return np.concatenate([[o[t - 24], o[t - 48], ld[t - 24], o[t - 24 - 23 : t - 24 + 1].mean()], onehot])

        X = np.array([design(oil, load, hours, t) for t in range(48, len(oil))])
        y = oil[48:]
        model = Ridge(alpha=1.0).fit(X, y)

        o_ext, l_ext = list(oil), list(load)
        preds: list[float] = []
        for step in range(horizon_hours):
            t = len(oil) + step
            hr_ext = np.concatenate([hours, (hours[-1] + 1 + np.arange(step + 1)) % 24])
            x = design(np.array(o_ext), np.array(l_ext), hr_ext, t)
            p = float(model.predict(x.reshape(1, -1))[0])
            preds.append(round(p, 2))
            o_ext.append(p)
            l_ext.append(l_ext[t - 24])  # load assumed to repeat its daily profile

        eta = next((float(i + 1) for i, p in enumerate(preds) if p >= breach_c), None)
        start = hourly.index[-1]
        return ForecastResult(
            model=self.name,
            horizon_hours=horizon_hours,
            timestamps=[(start + timedelta(hours=i + 1)).isoformat() for i in range(horizon_hours)],
            predicted_oil_temp_c=preds,
            thermal_breach_threshold_c=breach_c,
            thermal_breach_eta_hours=eta,
            history_hours_used=len(hourly),
        )


class PatchTSTForecaster:
    """Phase-2 deep forecaster. Requires `pip install neuralforecast` and a model trained on ETTm1 + ESP32 data."""

    name = "patchtst"

    def __init__(self) -> None:
        try:
            import neuralforecast  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "PatchTST is a Phase-2 module: install `neuralforecast` and train on 15-min ETTm1/ESP32 streams"
            ) from exc
        raise RuntimeError("PatchTST weights not trained yet; use the seasonal-ridge baseline until IoT streams exist")

    def forecast(self, history: pd.DataFrame, horizon_hours: int = 72, breach_c: float = DEFAULT_BREACH_C) -> ForecastResult:
        raise NotImplementedError


def get_forecaster(kind: str = "baseline") -> OilTempForecaster:
    return PatchTSTForecaster() if kind == "patchtst" else SeasonalRidgeForecaster()
