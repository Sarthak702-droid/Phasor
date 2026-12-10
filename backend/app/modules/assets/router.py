import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.modules.assets.schemas import (
    AddEngineerNoteRequest,
    CrewOut,
    FeederOut,
    GeoFeatureOut,
    NearbyDtOut,
    PairIoTRequest,
    SubdivisionOut,
    TransformerCreate,
)
from app.modules.assets.service import AssetsService
from app.modules.auth.service import require_roles

router = APIRouter(prefix="/assets", tags=["Assets & Spatial GIS"])


@router.get("/subdivisions", response_model=list[SubdivisionOut])
async def list_subdivisions(db: AsyncSession = Depends(get_db)):
    return await AssetsService.list_subdivisions(db)


@router.get("/feeders", response_model=list[FeederOut])
async def list_feeders(
    subdivision_code: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    return await AssetsService.list_feeders(db, subdivision_code)


@router.get("/feeders/geojson")
async def get_feeders_geojson(
    subdivision_code: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await AssetsService.get_feeders_geojson(db, subdivision_code)


@router.get("/crews", response_model=list[CrewOut])
async def list_crews(
    subdivision_code: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    return await AssetsService.list_crews(db, subdivision_code)


@router.post("/transformers", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_roles("DATA_ADMIN", "OPS_HEAD", "SUBDIV_ENGINEER"))])
async def create_transformer(
    body: TransformerCreate,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await AssetsService.create_transformer(db, body)


@router.patch("/transformers/{dt_id}/pair-iot", dependencies=[Depends(require_roles("DATA_ADMIN", "OPS_HEAD", "SUBDIV_ENGINEER"))])
async def pair_iot_node(
    dt_id: uuid.UUID,
    body: PairIoTRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await AssetsService.pair_iot_node(db, dt_id, body.iot_node_id)


@router.post("/transformers/{dt_id}/notes", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_roles("FIELD_LINEMAN", "SUBDIV_ENGINEER", "OPS_HEAD", "DATA_ADMIN"))])
async def add_engineer_note(
    dt_id: uuid.UUID,
    body: AddEngineerNoteRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await AssetsService.add_engineer_note(db, dt_id, body)


@router.patch("/notes/{log_id}/resolve", dependencies=[Depends(require_roles("SUBDIV_ENGINEER", "OPS_HEAD"))])
async def resolve_maintenance_note(
    log_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await AssetsService.resolve_note(db, log_id)


@router.get("/map", response_model=list[GeoFeatureOut])
async def get_feeder_risk_map(
    subdivision_code: str | None = Query(default=None),
    feeder_code: str | None = Query(default=None),
    risk_band: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    return await AssetsService.get_gis_map_features(db, subdivision_code, feeder_code, risk_band)


@router.get("/nearby", response_model=list[NearbyDtOut])
async def find_nearby_dts(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(default=5.0, gt=0, le=100),
    limit: int = Query(default=10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
):
    return await AssetsService.find_nearby_dts(db, lat, lon, radius_km, limit)
