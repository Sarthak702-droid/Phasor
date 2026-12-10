import math
from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class WindowSummary:
    rolling_max_load_pct: float
    current_streak_above_85: int
    max_streak_above_85: int
    total_slots_above_85: int
    total_slots_above_100: int


class SlidingWindowOverloadTracker:
    """
    Monotonic Deque sliding window tracker for DT loading stress.

    Complexity:
      - O(1) amortized per incoming telemetry sample
      - O(W) bounded memory for window size W (e.g. 96 slots = 24h at 15-min intervals)
    """

    def __init__(self, window_size: int = 96) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._idx = 0
        # Monotonic decreasing deque of (sample_index, load_pct)
        self._max_deque: deque[tuple[int, float]] = deque()
        self._ring: deque[float] = deque(maxlen=window_size)
        self._current_streak_85 = 0
        self._max_streak_85 = 0
        self._slots_above_85 = 0
        self._slots_above_100 = 0

    def push(self, load_pct: float) -> float:
        i = self._idx
        self._idx += 1

        if len(self._ring) == self.window_size:
            evicted = self._ring[0]
            if evicted >= 85.0:
                self._slots_above_85 -= 1
            if evicted >= 100.0:
                self._slots_above_100 -= 1

        self._ring.append(load_pct)
        if load_pct >= 85.0:
            self._slots_above_85 += 1
            self._current_streak_85 += 1
            self._max_streak_85 = max(self._max_streak_85, self._current_streak_85)
        else:
            self._current_streak_85 = 0

        if load_pct >= 100.0:
            self._slots_above_100 += 1

        while self._max_deque and self._max_deque[-1][1] <= load_pct:
            self._max_deque.pop()
        self._max_deque.append((i, load_pct))

        cutoff = i - self.window_size
        while self._max_deque and self._max_deque[0][0] <= cutoff:
            self._max_deque.popleft()

        return self._max_deque[0][1]

    def summary(self) -> WindowSummary:
        return WindowSummary(
            rolling_max_load_pct=self._max_deque[0][1] if self._max_deque else 0.0,
            current_streak_above_85=self._current_streak_85,
            max_streak_above_85=self._max_streak_85,
            total_slots_above_85=self._slots_above_85,
            total_slots_above_100=self._slots_above_100,
        )


class RapidOilDropDetector:
    """
    Monotonic Deque 60-second sliding-window detector for rapid oil theft or tank rupture.

    Maintains the rolling window maximum oil_level_pct in O(1) amortized time
    and triggers immediately when `window_max - current_oil_level >= drop_threshold_pct`.
    """

    def __init__(self, window_seconds: int = 60, drop_threshold_pct: float = 10.0) -> None:
        self.window_seconds = window_seconds
        self.drop_threshold_pct = drop_threshold_pct
        self._max_deque: deque[tuple[float, float]] = deque()

    def push(self, ts_epoch: float, oil_level_pct: float) -> tuple[bool, float]:
        cutoff = ts_epoch - self.window_seconds
        while self._max_deque and self._max_deque[0][0] < cutoff:
            self._max_deque.popleft()

        while self._max_deque and self._max_deque[-1][1] <= oil_level_pct:
            self._max_deque.pop()
        self._max_deque.append((ts_epoch, oil_level_pct))

        peak_in_window = self._max_deque[0][1]
        drop_pct = round(max(0.0, peak_in_window - oil_level_pct), 2)
        return drop_pct >= self.drop_threshold_pct, drop_pct


class WelfordOnlineStats:
    """
    Welford's numerically stable online algorithm for streaming mean, variance, and Z-score.
    Complexity: O(1) time & O(1) memory per update.
    Used to flag sudden abnormal load drops or sustained neutral current spikes.
    """

    def __init__(self, min_samples: int = 12) -> None:
        self.min_samples = min_samples
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def z_score(self, value: float) -> float:
        if self.count < self.min_samples:
            return 0.0
        std = self.std
        if std < 1e-6:
            return 0.0
        return (value - self.mean) / std

    def update(self, value: float) -> float:
        """Computes Z-score against prior baseline, then incorporates the sample."""
        z = self.z_score(value)
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        return z

    @property
    def variance(self) -> float:
        return self.m2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(max(self.variance, 0.0))


class EWMAThermalCoupler:
    """
    Exponentially Weighted Moving Average (EWMA) Thermal-to-Load Coupling monitor.

    Transformer top-oil rise follows IEC 60076-7 thermal dynamics proportional to (load_pct/100)^2.
    When measured oil_temp_c rises significantly above expected I^2R thermal baseline,
    it flags oil loss, radiator blockage, or internal winding hot-spot (thermal decoupling).
    """

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha
        self.ewma_temp_c: float | None = None
        self.ewma_load_sq: float | None = None

    def update(self, load_pct: float, oil_temp_c: float | None, ambient_temp_c: float = 34.0) -> dict[str, float | bool]:
        load_ratio_sq = (max(load_pct, 0.0) / 100.0) ** 2
        if self.ewma_load_sq is None:
            self.ewma_load_sq = load_ratio_sq
        else:
            self.ewma_load_sq = self.alpha * load_ratio_sq + (1.0 - self.alpha) * self.ewma_load_sq

        if oil_temp_c is None:
            return {"thermal_decoupling_c": 0.0, "is_thermal_anomaly": False}

        if self.ewma_temp_c is None:
            self.ewma_temp_c = oil_temp_c
        else:
            self.ewma_temp_c = self.alpha * oil_temp_c + (1.0 - self.alpha) * self.ewma_temp_c

        # Expected top-oil temp at rated load ~ ambient + 38C (ONAN standard)
        expected_oil_temp = ambient_temp_c + 38.0 * self.ewma_load_sq
        decoupling_c = self.ewma_temp_c - expected_oil_temp
        is_anomaly = decoupling_c >= 14.0 or self.ewma_temp_c >= 88.0
        return {
            "ewma_oil_temp_c": round(self.ewma_temp_c, 2),
            "expected_oil_temp_c": round(expected_oil_temp, 2),
            "thermal_decoupling_c": round(decoupling_c, 2),
            "is_thermal_anomaly": is_anomaly,
        }
