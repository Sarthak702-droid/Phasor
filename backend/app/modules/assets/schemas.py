from datetime import date
import uuid

from pydantic import BaseModel, Field


class SubdivisionOut(BaseModel):
    subdivision_code: str
    name: str
    division_name: str
    circle_zone: str
    state_discom: str
    depot_lat: float | None = None
    depot_lon: float | None = None


class FeederOut(BaseModel):
    feeder_id: uuid.UUID
    subdivision_code: str
    feeder_code: str
    feeder_name: str
    voltage_kv: float
    circle_zone: str
    substation_name: str | None = None
    dt_count: int = 0
    critical_count: int = 0


class CrewOut(BaseModel):
    crew_id: uuid.UUID
    subdivision_code: str
    crew_code: str
    lead_name: str
    phone: str
    active_order_count: int
    is_available: bool
    preferred_lang: str
    current_lat: float | None = None
    current_lon: float | None = None


class TransformerCreate(BaseModel):
    dt_code: str = Field(..., max_length=40)
    feeder_code: str
    rated_kva: int = Field(..., gt=0)
    install_date: date
    winding_type: str = Field(default="AL", pattern="^(AL|CU)$")
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    replacement_cost_inr: float = Field(default=280000.0, gt=0)
    criticality_weight: float = Field(default=1.0, gt=0)
    consumers_connected: int = Field(default=85, ge=1)
    location_label: str | None = None
    iot_node_id: str | None = None


class PairIoTRequest(BaseModel):
    iot_node_id: str | None = Field(default=None, max_length=64)


class AddEngineerNoteRequest(BaseModel):
    raw_work_note: str = Field(..., min_length=2, max_length=2000)
    is_failure_event: bool = False


class GeoFeatureOut(BaseModel):
    dt_id: uuid.UUID
    dt_code: str
    feeder_code: str
    feeder_name: str
    rated_kva: int
    winding_type: str
    lat: float
    lon: float
    location_label: str | None
    status: str
    iot_node_id: str | None
    iot_live: bool
    prob_30d: float | None = None
    risk_band: str | None = None
    subdivision_rank: int | None = None
    top_fault_tag: str | None = None
    active_order_status: str | None = None


class NearbyDtOut(BaseModel):
    dt_id: uuid.UUID
    dt_code: str
    distance_km: float
    risk_band: str | None = None
    prob_30d: float | None = None
    lat: float
    lon: float
