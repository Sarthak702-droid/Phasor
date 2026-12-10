import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.db.redis_client import redis_manager

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DomainEvent:
    event_type: str
    payload: dict[str, Any]
    occurred_at: datetime = field(default_factory=lambda: datetime.now(UTC))


EventHandler = Callable[[DomainEvent], Awaitable[None]]


class DomainEventBus:
    """In-process async domain event bus + Redis Stream bridge for heavy ML jobs."""

    def __init__(self) -> None:
        self._handlers: dict[str, list[EventHandler]] = {}

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        self._handlers.setdefault(event_type, []).append(handler)

    async def publish(self, event: DomainEvent, *, enqueue_async: bool = False) -> str | None:
        for handler in self._handlers.get(event.event_type, []):
            try:
                await handler(event)
            except Exception as exc:
                logger.exception("DomainEvent handler failed for %s: %s", event.event_type, exc)

        if enqueue_async:
            return await redis_manager.enqueue_ml_job(event.event_type, event.payload)
        return None


event_bus = DomainEventBus()
