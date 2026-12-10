from typing import Any

import orjson
import redis.asyncio as aioredis

from app.config import get_settings

settings = get_settings()


class RedisManager:
    """Centralized Redis helper for Cache-Aside ZSET queues, Pub/Sub, Streams & IoT Watchdog."""

    QUEUE_ZSET_PREFIX = "phasor:queue:zset:"
    QUEUE_META_HASH_PREFIX = "phasor:queue:meta:"
    IOT_HEARTBEAT_ZSET = "phasor:iot:heartbeats"
    IOT_HYSTERESIS_PREFIX = "phasor:iot:hyst:"
    IOT_PUBSUB_CHANNEL_PREFIX = "phasor:ws:subdiv:"
    ML_STREAM_KEY = "phasor:ml:jobs"
    ML_CONSUMER_GROUP = "phasor_ml_workers"

    def __init__(self) -> None:
        self._client: aioredis.Redis | None = None

    async def connect(self) -> aioredis.Redis:
        if self._client is None:
            self._client = aioredis.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
                max_connections=50,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> aioredis.Redis:
        if self._client is None:
            raise RuntimeError("RedisManager is not connected")
        return self._client

    async def cache_subdivision_queue(
        self,
        subdivision_code: str,
        rows: list[dict[str, Any]],
        ttl_seconds: int | None = None,
    ) -> None:
        r = await self.connect()
        zkey = f"{self.QUEUE_ZSET_PREFIX}{subdivision_code}"
        hkey = f"{self.QUEUE_META_HASH_PREFIX}{subdivision_code}"
        ttl = ttl_seconds or settings.CACHE_QUEUE_TTL_SECONDS

        pipe = r.pipeline(transaction=True)
        pipe.delete(zkey, hkey)
        if rows:
            z_mapping = {str(row["dt_id"]): float(row["composite_priority_score"]) for row in rows}
            h_mapping = {str(row["dt_id"]): orjson.dumps(row).decode("utf-8") for row in rows}
            pipe.zadd(zkey, z_mapping)
            pipe.hset(hkey, mapping=h_mapping)
            pipe.expire(zkey, ttl)
            pipe.expire(hkey, ttl)
        await pipe.execute()

    async def get_cached_subdivision_queue(
        self,
        subdivision_code: str,
        limit: int = 100,
    ) -> list[dict[str, Any]] | None:
        r = await self.connect()
        zkey = f"{self.QUEUE_ZSET_PREFIX}{subdivision_code}"
        hkey = f"{self.QUEUE_META_HASH_PREFIX}{subdivision_code}"
        dt_ids = await r.zrevrange(zkey, 0, max(limit - 1, 0))
        if not dt_ids:
            return None
        raw_items = await r.hmget(hkey, dt_ids)
        result: list[dict[str, Any]] = []
        for idx, raw in enumerate(raw_items, start=1):
            if raw is None:
                return None
            item = orjson.loads(raw)
            item["live_rank"] = idx
            result.append(item)
        return result

    async def promote_dt_in_queue(
        self,
        subdivision_code: str,
        dt_id: str,
        boosted_score: float,
        updated_fields: dict[str, Any] | None = None,
    ) -> None:
        """O(log N) live rank promotion in Redis ZSET when an ESP32 IoT breach occurs."""
        r = await self.connect()
        zkey = f"{self.QUEUE_ZSET_PREFIX}{subdivision_code}"
        hkey = f"{self.QUEUE_META_HASH_PREFIX}{subdivision_code}"
        if not await r.exists(zkey):
            return
        pipe = r.pipeline(transaction=True)
        pipe.zadd(zkey, {dt_id: boosted_score})
        if updated_fields:
            raw = await r.hget(hkey, dt_id)
            if raw:
                payload = orjson.loads(raw)
                payload.update(updated_fields)
                payload["composite_priority_score"] = boosted_score
                pipe.hset(hkey, dt_id, orjson.dumps(payload).decode("utf-8"))
        await pipe.execute()

    async def invalidate_subdivision_queue(self, subdivision_code: str | None = None) -> None:
        r = await self.connect()
        if subdivision_code:
            await r.delete(
                f"{self.QUEUE_ZSET_PREFIX}{subdivision_code}",
                f"{self.QUEUE_META_HASH_PREFIX}{subdivision_code}",
            )
            return
        async for key in r.scan_iter(match=f"{self.QUEUE_ZSET_PREFIX}*"):
            await r.delete(key)
        async for key in r.scan_iter(match=f"{self.QUEUE_META_HASH_PREFIX}*"):
            await r.delete(key)

    async def record_iot_heartbeat(self, dt_id: str, ts_epoch: float) -> None:
        r = await self.connect()
        await r.zadd(self.IOT_HEARTBEAT_ZSET, {dt_id: ts_epoch})

    async def get_iot_last_seen(self, dt_id: str) -> float | None:
        r = await self.connect()
        return await r.zscore(self.IOT_HEARTBEAT_ZSET, dt_id)

    async def publish_telemetry_event(self, subdivision_code: str, payload: dict[str, Any]) -> None:
        r = await self.connect()
        channel = f"{self.IOT_PUBSUB_CHANNEL_PREFIX}{subdivision_code}"
        await r.publish(channel, orjson.dumps(payload).decode("utf-8"))

    # ------------------------------------------------------------------ spec §4.3 global priority queue

    @property
    def priority_queue_key(self) -> str:
        return settings.PRIORITY_QUEUE_KEY

    @property
    def priority_meta_key(self) -> str:
        return f"{settings.PRIORITY_QUEUE_KEY}:meta"

    async def sync_priority_queue(self, rows: list[dict[str, Any]], *, replace: bool) -> None:
        """ZADD (dt_id, risk_score) for O(log N) Top-K reads; HSET carries the display payload."""
        r = await self.connect()
        pipe = r.pipeline(transaction=True)
        if replace:
            pipe.delete(self.priority_queue_key, self.priority_meta_key)
        if rows:
            pipe.zadd(self.priority_queue_key, {str(x["dt_id"]): float(x["risk_score"]) for x in rows})
            pipe.hset(
                self.priority_meta_key,
                mapping={str(x["dt_id"]): orjson.dumps(x).decode("utf-8") for x in rows},
            )
        await pipe.execute()

    async def get_priority_queue(self, limit: int, offset: int = 0) -> list[dict[str, Any]] | None:
        r = await self.connect()
        ranked = await r.zrevrange(self.priority_queue_key, offset, offset + max(limit - 1, 0), withscores=True)
        if not ranked:
            return None
        raw = await r.hmget(self.priority_meta_key, [dt for dt, _ in ranked])
        out: list[dict[str, Any]] = []
        for i, ((dt_id, score), payload) in enumerate(zip(ranked, raw), start=offset + 1):
            item = orjson.loads(payload) if payload else {"dt_id": dt_id}
            item["risk_score"] = float(score)
            item["rank"] = i
            out.append(item)
        return out

    async def enqueue_ml_job(self, job_type: str, payload: dict[str, Any]) -> str:
        r = await self.connect()
        msg_id = await r.xadd(
            self.ML_STREAM_KEY,
            {
                "job_type": job_type,
                "payload": orjson.dumps(payload).decode("utf-8"),
            },
            maxlen=5000,
            approximate=True,
        )
        return str(msg_id)


redis_manager = RedisManager()
