import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import AuditLog, UserAccount
from app.db.session import get_db

settings = get_settings()


class AuthService:
    @staticmethod
    def hash_password(password: str) -> str:
        salt = secrets.token_hex(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
        return f"{salt}${dk.hex()}"

    @staticmethod
    def verify_password(password: str, stored_hash: str) -> bool:
        try:
            salt, expected_hex = stored_hash.split("$", 1)
            dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
            return hmac.compare_digest(dk.hex(), expected_hex)
        except Exception:
            return False

    @staticmethod
    def _sign_payload(payload: dict[str, Any]) -> str:
        b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("utf-8").rstrip("=")
        sig = hmac.new(
            settings.AUTH_TOKEN_SECRET.encode("utf-8"), b64.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return f"{b64}.{sig}"

    @classmethod
    def issue_token(cls, user: UserAccount, ttl_seconds: int = 86400) -> str:
        payload = {
            "sub": str(user.user_id),
            "token_type": "human_rbac",
            "username": user.username,
            "full_name": user.full_name,
            "role": user.role,
            "subdivision_code": user.subdivision_code,
            "crew_id": str(user.crew_id) if user.crew_id else None,
            "exp": int(time.time()) + ttl_seconds,
        }
        return cls._sign_payload(payload)

    @classmethod
    def issue_iot_device_token(
        cls,
        dt_id: str,
        iot_node_id: str,
        ttl_seconds: int = 86400 * 30,
    ) -> str:
        """Mint a machine-to-machine Bearer token scoped strictly to WRITE telemetry for one DT."""
        payload = {
            "sub": dt_id,
            "dt_id": dt_id,
            "iot_node_id": iot_node_id,
            "token_type": "iot_m2m",
            "scope": "iot:telemetry:write",
            "exp": int(time.time()) + ttl_seconds,
        }
        return cls._sign_payload(payload)

    @staticmethod
    def decode_token(token: str) -> dict[str, Any]:
        try:
            b64, sig = token.split(".", 1)
            expected_sig = hmac.new(
                settings.AUTH_TOKEN_SECRET.encode("utf-8"), b64.encode("utf-8"), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                raise ValueError("Invalid signature")
            padded = b64 + "=" * (-len(b64) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                raise ValueError("Token expired")
            return payload
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired auth token: {exc}",
            )

    @classmethod
    def verify_iot_device_token(cls, token: str, target_iot_node_id: str) -> dict[str, Any]:
        """Enforce M2M scope and prevent cross-DT telemetry spoofing."""
        payload = cls.decode_token(token)
        if payload.get("token_type") != "iot_m2m" or payload.get("scope") != "iot:telemetry:write":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Split Auth violation: Human or non-M2M token cannot ingest device telemetry",
            )
        if payload.get("iot_node_id") != target_iot_node_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Device token scoped to '{payload.get('iot_node_id')}' cannot write for '{target_iot_node_id}'",
            )
        return payload

    @classmethod
    async def login(cls, db: AsyncSession, username: str, password: str) -> dict[str, Any]:
        user = (
            await db.execute(select(UserAccount).where(UserAccount.username == username))
        ).scalar_one_or_none()
        if user is None or not user.is_active or not cls.verify_password(password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
            )
        token = cls.issue_token(user)
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "user_id": str(user.user_id),
                "username": user.username,
                "full_name": user.full_name,
                "role": user.role,
                "subdivision_code": user.subdivision_code,
                "crew_id": str(user.crew_id) if user.crew_id else None,
            },
        }


async def get_optional_current_user(
    authorization: str | None = Header(default=None),
) -> dict[str, Any] | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    return AuthService.decode_token(token)


async def require_current_user(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    payload = AuthService.decode_token(token)
    if payload.get("token_type") == "iot_m2m":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Split Auth violation: IoT M2M token cannot access human endpoints",
        )
    return payload


def require_roles(*allowed_roles: str):
    async def _guard(user: dict[str, Any] = Depends(require_current_user)) -> dict[str, Any]:
        if user.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.get('role')}' lacks permission; required one of {allowed_roles}",
            )
        return user

    return _guard


class AuditService:
    @staticmethod
    async def record(
        db: AsyncSession,
        *,
        actor: str,
        action: str,
        entity_type: str,
        entity_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        db.add(
            AuditLog(
                actor=actor,
                action=action,
                entity_type=entity_type,
                entity_id=entity_id,
                details=details or {},
            )
        )

    @staticmethod
    async def list_logs(
        db: AsyncSession,
        entity_type: str | None = None,
        entity_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        stmt = select(AuditLog).order_by(desc(AuditLog.created_at)).limit(limit)
        if entity_type:
            stmt = stmt.where(AuditLog.entity_type == entity_type)
        if entity_id:
            stmt = stmt.where(AuditLog.entity_id == entity_id)
        rows = (await db.execute(stmt)).scalars().all()
        return [
            {
                "audit_id": r.audit_id,
                "actor": r.actor,
                "action": r.action,
                "entity_type": r.entity_type,
                "entity_id": r.entity_id,
                "details": r.details,
                "created_at": r.created_at,
            }
            for r in rows
        ]
