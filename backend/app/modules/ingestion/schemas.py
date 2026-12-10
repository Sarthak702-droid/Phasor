import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel


class IngestionJobOut(BaseModel):
    job_id: uuid.UUID
    source_type: str
    filename: str
    file_sha256: str
    status: str
    total_rows: int
    accepted_rows: int
    quarantined_rows: int
    summary_json: dict[str, Any]
    created_at: datetime
    completed_at: datetime | None = None


class QuarantineRowOut(BaseModel):
    id: int
    row_number: int
    raw_payload: dict[str, Any]
    error_reason: str
