from datetime import datetime

from pydantic import BaseModel, Field


class IoTTelemetryPayload(BaseModel):
    iot_node_id: str = Field(..., min_length=2, max_length=64)
    ts: datetime | None = None
    load_kva: float = Field(..., ge=0.0, le=50000.0)
    i_r: float = Field(..., ge=0.0, le=5000.0)
    i_y: float = Field(..., ge=0.0, le=5000.0)
    i_b: float = Field(..., ge=0.0, le=5000.0)
    i_neutral: float | None = Field(default=None, ge=0.0)
    v_ln_avg: float | None = Field(default=230.0, ge=0.0, le=1000.0)
    # Physical sensor range (-10..150C) is enforced at the quarantine boundary so DS18B20 -127C
    # disconnect faults are persisted with sensor_fault_flag=TRUE instead of poisoning ML.
    oil_temp_c: float | None = Field(default=None, ge=-200.0, le=500.0)
    ambient_temp_c: float | None = Field(default=34.0, ge=-30.0, le=100.0)
    oil_level_pct: float | None = Field(default=None, ge=-10.0, le=150.0)
    vibration_rms: float | None = Field(default=None, ge=0.0, le=200.0)
