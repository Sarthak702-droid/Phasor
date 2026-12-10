"""
Transformer thermal physics (IEEE C57.91-2011, Clause 7) and electrical stress indices.

Pure numpy functions shared by the training-fleet simulator and the live feature
builder so that training and serving compute features identically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# IEEE C57.91 reference: 110 °C hot-spot for 65 °C-rise thermally upgraded paper.
AGING_REFERENCE_C = 110.0
AGING_B_CONSTANT = 15000.0


@dataclass(frozen=True, slots=True)
class ThermalParams:
    """IEEE C57.91 Table 4 defaults for small ONAN distribution transformers."""

    top_oil_rise_rated_c: float = 55.0  # ΔΘ_TO,R
    hotspot_gradient_rated_c: float = 25.0  # ΔΘ_H,R (hot spot over top oil)
    loss_ratio_r: float = 5.0  # load loss / no-load loss at rated load
    oil_exponent_n: float = 0.8
    winding_exponent_m: float = 0.8
    oil_time_constant_min: float = 180.0
    winding_time_constant_min: float = 7.0


ONAN = ThermalParams()


def aging_acceleration_factor(hotspot_c: np.ndarray | float) -> np.ndarray:
    """F_AA(t) = exp(15000/383 − 15000/(Θ_H + 273))."""
    theta = np.asarray(hotspot_c, dtype=float)
    return np.exp(AGING_B_CONSTANT / (AGING_REFERENCE_C + 273.0) - AGING_B_CONSTANT / (theta + 273.0))


def _first_order_response(target: np.ndarray, dt_min: np.ndarray, tau_min: float, initial: float) -> np.ndarray:
    if target.size == 0:
        return target.copy()
    if target.size > 1 and np.allclose(dt_min, dt_min[0]):
        # Uniform sampling: y[i] = y[i-1] + a·(x[i] − y[i-1]) is a 1-pole IIR filter.
        from scipy.signal import lfilter

        a = 1.0 - np.exp(-max(float(dt_min[0]), 0.0) / tau_min)
        y, _ = lfilter([a], [1.0, a - 1.0], target, zi=[(1.0 - a) * initial])
        return np.asarray(y)
    out = np.empty_like(target)
    state = initial
    for i in range(target.shape[0]):
        alpha = 1.0 - np.exp(-max(dt_min[i], 0.0) / tau_min)
        state = state + alpha * (target[i] - state)
        out[i] = state
    return out


def simulate_top_oil_and_hotspot(
    load_pu: np.ndarray,
    ambient_c: np.ndarray,
    dt_min: np.ndarray,
    params: ThermalParams = ONAN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transient IEEE C57.91 Clause 7 model.

    ΔΘ_TO,U = ΔΘ_TO,R · ((K²R + 1)/(R + 1))^n,  ΔΘ_H,U = ΔΘ_H,R · K^(2m)
    Θ_H = Θ_A + ΔΘ_TO + ΔΘ_H, each rise following a first-order exponential response.
    """
    k = np.clip(np.asarray(load_pu, dtype=float), 0.0, 3.0)
    amb = np.asarray(ambient_c, dtype=float)
    dt = np.asarray(dt_min, dtype=float)
    r = params.loss_ratio_r
    to_ult = params.top_oil_rise_rated_c * ((k**2 * r + 1.0) / (r + 1.0)) ** params.oil_exponent_n
    hs_ult = params.hotspot_gradient_rated_c * k ** (2.0 * params.winding_exponent_m)
    to_rise = _first_order_response(to_ult, dt, params.oil_time_constant_min, float(to_ult[0]) if len(k) else 0.0)
    hs_rise = _first_order_response(hs_ult, dt, params.winding_time_constant_min, float(hs_ult[0]) if len(k) else 0.0)
    top_oil = amb + to_rise
    return top_oil, top_oil + hs_rise


def hotspot_from_measured_top_oil(
    top_oil_c: np.ndarray,
    load_pu: np.ndarray,
    params: ThermalParams = ONAN,
) -> np.ndarray:
    """When top-oil temperature is measured, Θ_H = Θ_TO + ΔΘ_H,R · K^(2m) (steady-state gradient)."""
    k = np.clip(np.asarray(load_pu, dtype=float), 0.0, 3.0)
    return np.asarray(top_oil_c, dtype=float) + params.hotspot_gradient_rated_c * k ** (2.0 * params.winding_exponent_m)


def three_phase_unbalance_index(i_r: np.ndarray, i_y: np.ndarray, i_b: np.ndarray) -> np.ndarray:
    """(max(I_R, I_Y, I_B) − min(I_R, I_Y, I_B)) / mean(I_R, I_Y, I_B)."""
    stack = np.vstack([np.abs(i_r), np.abs(i_y), np.abs(i_b)]).astype(float)
    mean = np.clip(stack.mean(axis=0), 1e-6, None)
    return (stack.max(axis=0) - stack.min(axis=0)) / mean


def equivalent_aging(aaf: np.ndarray, dt_hours: np.ndarray) -> tuple[float, float]:
    """Returns (F_EQA time-weighted mean, loss-of-life hours ∑ F_AA·Δt)."""
    if aaf.size == 0:
        return float("nan"), float("nan")
    w = np.clip(np.asarray(dt_hours, dtype=float), 0.0, None)
    total = float(w.sum())
    lol = float(np.sum(aaf * w))
    return (lol / total if total > 0 else float(np.mean(aaf))), lol
