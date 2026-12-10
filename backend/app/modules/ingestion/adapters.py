from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class CanonicalTelemetryRecord(BaseModel):
    """Canonical internal telemetry schema produced by all ingestion adapters."""

    dt_code: str
    ts: datetime
    source: str
    load_kva: float = Field(..., ge=0.0)
    i_r: float = Field(..., ge=0.0)
    i_y: float = Field(..., ge=0.0)
    i_b: float = Field(..., ge=0.0)
    i_neutral: float | None = Field(default=None, ge=0.0)
    v_ln_avg: float | None = Field(default=None, ge=0.0)
    phase_unbalance_pct: float | None = None
    oil_temp_c: float | None = None
    ambient_temp_c: float | None = None
    oil_level_pct: float | None = None
    vibration_rms: float | None = None
    sensor_fault_flag: bool = False
    sensor_fault_reason: str | None = None

    @staticmethod
    def compute_phase_unbalance(i_r: float, i_y: float, i_b: float) -> float:
        avg = (i_r + i_y + i_b) / 3.0
        if avg <= 1e-6:
            return 0.0
        max_dev = max(abs(i_r - avg), abs(i_y - avg), abs(i_b - avg))
        return round((max_dev / avg) * 100.0, 2)

    def check_physical_bounds(self, rated_kva: int) -> tuple[float, float, bool, str | None]:
        """
        Strict physical boundary validator for DS18B20/CT sensor wiring faults.
        Returns `(load_pct, phase_unbalance_pct, sensor_fault_flag, sensor_fault_reason)`.
        """
        load_pct = round((self.load_kva / max(rated_kva, 1)) * 100.0, 2)
        unbalance = (
            self.phase_unbalance_pct
            if self.phase_unbalance_pct is not None
            else self.compute_phase_unbalance(self.i_r, self.i_y, self.i_b)
        )

        reasons: list[str] = []
        if self.oil_temp_c is not None:
            if abs(self.oil_temp_c - (-127.0)) < 0.05:
                reasons.append("DS18B20_DISCONNECT_-127C")
            elif self.oil_temp_c < -10.0 or self.oil_temp_c > 150.0:
                reasons.append(f"OIL_TEMP_OUT_OF_BOUNDS_{self.oil_temp_c}C")

        if load_pct > 250.0:
            reasons.append(f"LOAD_PCT_IMPLAUSIBLE_{load_pct}%")

        if self.oil_level_pct is not None and (self.oil_level_pct < 0.0 or self.oil_level_pct > 100.0):
            reasons.append(f"OIL_LEVEL_OUT_OF_BOUNDS_{self.oil_level_pct}%")

        if reasons:
            return load_pct, unbalance, True, "; ".join(reasons)[:120]
        return load_pct, unbalance, False, None


class CanonicalWeatherRecord(BaseModel):
    ts: datetime
    ambient_temp_c: float
    relative_humidity_pct: float | None = None
    rain_mm: float = 0.0


class TelemetrySourceAdapter(ABC):
    """Adapter boundary converting external DISCOM/IoT formats into CanonicalTelemetryRecord."""

    @abstractmethod
    def adapt(self, raw_payload: dict[str, Any]) -> CanonicalTelemetryRecord:
        raise NotImplementedError


class CsvTelemetryAdapter(TelemetrySourceAdapter):
    """Standard PHASOR CSV column adapter."""

    def adapt(self, raw_payload: dict[str, Any]) -> CanonicalTelemetryRecord:
        dt_code = (raw_payload.get("dt_code") or "").strip()
        ts_raw = (raw_payload.get("ts") or "").strip()
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        load_kva = float(raw_payload.get("load_kva") if raw_payload.get("load_kva") not in (None, "") else -1)
        i_r = float(raw_payload.get("i_r") if raw_payload.get("i_r") not in (None, "") else -1)
        i_y = float(raw_payload.get("i_y") if raw_payload.get("i_y") not in (None, "") else -1)
        i_b = float(raw_payload.get("i_b") if raw_payload.get("i_b") not in (None, "") else -1)
        if not dt_code or load_kva < 0 or i_r < 0 or i_y < 0 or i_b < 0:
            raise ValueError("Missing dt_code or negative load_kva/phase current")

        return CanonicalTelemetryRecord(
            dt_code=dt_code,
            ts=ts,
            source="CSV",
            load_kva=load_kva,
            i_r=i_r,
            i_y=i_y,
            i_b=i_b,
            phase_unbalance_pct=(
                float(raw_payload["phase_unbalance_pct"])
                if raw_payload.get("phase_unbalance_pct") not in (None, "")
                else None
            ),
            oil_temp_c=(
                float(raw_payload["oil_temp_c"])
                if raw_payload.get("oil_temp_c") not in (None, "")
                else None
            ),
            ambient_temp_c=(
                float(raw_payload["ambient_temp_c"])
                if raw_payload.get("ambient_temp_c") not in (None, "")
                else None
            ),
            oil_level_pct=(
                float(raw_payload["oil_level_pct"])
                if raw_payload.get("oil_level_pct") not in (None, "")
                else None
            ),
        )


class DiscomIS15959MdmsAdapter(TelemetrySourceAdapter):
    """
    Adapter for Indian DISCOM IS 15959 / DLMS COSEM MDMS 15-minute CSV exports.
    Supports standard utility column headers (`DTR_CODE`, `DATE_TIME`, `KVA_TOT`/`KW_TOT`,
    `I_R`/`IR`, `I_Y`/`IY`, `I_B`/`IB`, `OTI_TEMP`).
    """

    def adapt(self, raw_payload: dict[str, Any]) -> CanonicalTelemetryRecord:
        dt_code = (
            raw_payload.get("DTR_CODE")
            or raw_payload.get("DT_CODE")
            or raw_payload.get("dt_code")
            or ""
        ).strip()
        ts_raw = (
            raw_payload.get("DATE_TIME")
            or raw_payload.get("TIME_STAMP")
            or raw_payload.get("ts")
            or ""
        ).strip()
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        kva_val = raw_payload.get("KVA_TOT") or raw_payload.get("KVA") or raw_payload.get("load_kva")
        if kva_val in (None, "") and raw_payload.get("KW_TOT") not in (None, ""):
            pf = float(raw_payload.get("PF") or 0.9)
            kva_val = float(raw_payload["KW_TOT"]) / max(pf, 0.5)

        load_kva = float(kva_val if kva_val not in (None, "") else -1)
        i_r = float(raw_payload.get("IR") or raw_payload.get("I_R") or raw_payload.get("i_r") or -1)
        i_y = float(raw_payload.get("IY") or raw_payload.get("I_Y") or raw_payload.get("i_y") or -1)
        i_b = float(raw_payload.get("IB") or raw_payload.get("I_B") or raw_payload.get("i_b") or -1)
        if not dt_code or load_kva < 0 or i_r < 0 or i_y < 0 or i_b < 0:
            raise ValueError("Invalid IS 15959 MDMS row: missing DTR_CODE, load, or phase currents")

        oti = raw_payload.get("OTI_TEMP") or raw_payload.get("oil_temp_c")
        oil_lvl = raw_payload.get("OIL_LVL") or raw_payload.get("oil_level_pct")
        return CanonicalTelemetryRecord(
            dt_code=dt_code,
            ts=ts,
            source="CSV",
            load_kva=round(load_kva, 2),
            i_r=i_r,
            i_y=i_y,
            i_b=i_b,
            oil_temp_c=float(oti) if oti not in (None, "") else None,
            oil_level_pct=float(oil_lvl) if oil_lvl not in (None, "") else None,
        )


class Esp32PacketAdapter(TelemetrySourceAdapter):
    """Adapter for live ESP32 HTTP/MQTT telemetry JSON packets."""

    def adapt(self, raw_payload: dict[str, Any]) -> CanonicalTelemetryRecord:
        ts = raw_payload.get("ts") or datetime.now(UTC)
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        return CanonicalTelemetryRecord(
            dt_code=str(raw_payload["dt_code"]),
            ts=ts,
            source=str(raw_payload.get("source") or "IOT_HTTP"),
            load_kva=float(raw_payload["load_kva"]),
            i_r=float(raw_payload["i_r"]),
            i_y=float(raw_payload["i_y"]),
            i_b=float(raw_payload["i_b"]),
            i_neutral=float(raw_payload["i_neutral"]) if raw_payload.get("i_neutral") is not None else None,
            v_ln_avg=float(raw_payload["v_ln_avg"]) if raw_payload.get("v_ln_avg") is not None else None,
            oil_temp_c=float(raw_payload["oil_temp_c"]) if raw_payload.get("oil_temp_c") is not None else None,
            ambient_temp_c=(
                float(raw_payload["ambient_temp_c"]) if raw_payload.get("ambient_temp_c") is not None else 34.0
            ),
            oil_level_pct=float(raw_payload["oil_level_pct"]) if raw_payload.get("oil_level_pct") is not None else None,
            vibration_rms=float(raw_payload["vibration_rms"]) if raw_payload.get("vibration_rms") is not None else None,
        )


class OpenMeteoWeatherAdapter:
    """Adapter converting Open-Meteo hourly JSON payloads to CanonicalWeatherRecord list."""

    @staticmethod
    def adapt_hourly_json(payload: dict[str, Any]) -> list[CanonicalWeatherRecord]:
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        humids = hourly.get("relative_humidity_2m") or []
        rains = hourly.get("rain") or []
        records: list[CanonicalWeatherRecord] = []
        for idx, t_str in enumerate(times):
            if idx >= len(temps) or temps[idx] is None:
                continue
            ts = datetime.fromisoformat(str(t_str).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            records.append(
                CanonicalWeatherRecord(
                    ts=ts,
                    ambient_temp_c=float(temps[idx]),
                    relative_humidity_pct=float(humids[idx]) if idx < len(humids) and humids[idx] is not None else None,
                    rain_mm=float(rains[idx]) if idx < len(rains) and rains[idx] is not None else 0.0,
                )
            )
        return records
