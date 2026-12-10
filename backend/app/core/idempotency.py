import hashlib
from typing import Any

import orjson
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import IdempotencyRecord


class IdempotencyService:
    """
    Guarantees exactly-once execution for offline-first Lineman PWA sync mutations.
    Stores (idempotency_key, request_hash, response_status, response_body) in PostgreSQL.
    """

    @staticmethod
    def hash_payload(payload: Any) -> str:
        raw = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    async def check_existing(
        cls,
        db: AsyncSession,
        idempotency_key: str,
        endpoint: str,
        payload: Any,
    ) -> tuple[int, dict[str, Any]] | None:
        req_hash = cls.hash_payload(payload)
        stmt = select(IdempotencyRecord).where(IdempotencyRecord.idempotency_key == idempotency_key)
        rec = (await db.execute(stmt)).scalar_one_or_none()
        if rec is None:
            return None
        if rec.request_hash != req_hash or rec.endpoint != endpoint:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency-Key reused with a different request payload",
            )
        return rec.response_status, rec.response_body

    @classmethod
    async def save_record(
        cls,
        db: AsyncSession,
        idempotency_key: str,
        endpoint: str,
        payload: Any,
        response_status: int,
        response_body: dict[str, Any],
    ) -> None:
        rec = IdempotencyRecord(
            idempotency_key=idempotency_key,
            endpoint=endpoint,
            request_hash=cls.hash_payload(payload),
            response_status=response_status,
            response_body=response_body,
        )
        db.add(rec)
