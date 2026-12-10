import time
import uuid

from app.db.redis_client import redis_manager

_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_sec = tonumber(ARGV[2])
local now_ms = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])
local ttl_sec = tonumber(ARGV[5])

local data = redis.call("HMGET", key, "tokens", "last_refill_ms")
local tokens = tonumber(data[1])
local last_refill_ms = tonumber(data[2])

if tokens == nil or last_refill_ms == nil then
    tokens = capacity
    last_refill_ms = now_ms
else
    local elapsed_sec = math.max(0, (now_ms - last_refill_ms) / 1000.0)
    tokens = math.min(capacity, tokens + (elapsed_sec * refill_per_sec))
    last_refill_ms = now_ms
end

local allowed = 0
if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
end

redis.call("HMSET", key, "tokens", tokens, "last_refill_ms", last_refill_ms)
redis.call("EXPIRE", key, ttl_sec)
return {allowed, math.floor(tokens)}
"""


class TokenBucketRateLimiter:
    """
    Atomic Redis Lua Token Bucket Rate Limiter for IoT Edge Nodes (ESP32).

    Prevents a boot-looping or spoofed pole sensor from flooding FastAPI/TimescaleDB
    while permitting bounded telemetry bursts up to `capacity`.
    Time complexity: O(1) inside Redis single-threaded Lua execution.
    """

    KEY_PREFIX = "phasor:tbucket:"

    @classmethod
    async def consume(
        cls,
        subject_key: str,
        *,
        capacity: int = 20,
        refill_per_sec: float = 2.0,
        tokens: int = 1,
    ) -> tuple[bool, int]:
        r = await redis_manager.connect()
        key = f"{cls.KEY_PREFIX}{subject_key}"
        now_ms = int(time.time() * 1000)
        ttl_sec = max(60, int((capacity / max(refill_per_sec, 0.1)) * 2))
        res = await r.eval(
            _TOKEN_BUCKET_LUA,
            1,
            key,
            capacity,
            refill_per_sec,
            now_ms,
            tokens,
            ttl_sec,
        )
        allowed = bool(int(res[0]))
        remaining = int(res[1])
        return allowed, remaining


class SlidingWindowRateLimiter:
    """
    Distributed Redis ZSET Sliding-Window Rate Limiter.
    Complexity: O(log M) per request where M is requests inside the active window.
    """

    KEY_PREFIX = "phasor:ratelimit:"

    @classmethod
    async def allow_request(
        cls,
        subject_key: str,
        max_requests: int,
        window_seconds: int = 60,
    ) -> tuple[bool, int]:
        r = await redis_manager.connect()
        key = f"{cls.KEY_PREFIX}{subject_key}"
        now_ms = int(time.time() * 1000)
        window_start_ms = now_ms - (window_seconds * 1000)
        member = f"{now_ms}:{uuid.uuid4().hex[:8]}"

        pipe = r.pipeline(transaction=True)
        pipe.zremrangebyscore(key, 0, window_start_ms)
        pipe.zcard(key)
        pipe.zadd(key, {member: now_ms})
        pipe.expire(key, window_seconds + 5)
        _, current_count, _, _ = await pipe.execute()

        if current_count >= max_requests:
            await r.zrem(key, member)
            return False, 0

        remaining = max(0, max_requests - (current_count + 1))
        return True, remaining
