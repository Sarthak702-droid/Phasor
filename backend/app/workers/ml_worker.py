import asyncio
import json
import logging
import socket
import time
from datetime import UTC, datetime, timedelta

from redis.exceptions import ResponseError
from sqlalchemy import text

from app.config import get_settings
from app.db.redis_client import redis_manager
from app.db.session import AsyncSessionLocal
from app.modules.risk_ml.service import RiskScoringService, retrain_and_rescore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] ml_worker: %(message)s")
logger = logging.getLogger(__name__)
settings = get_settings()

RETRAIN_JOBS = {"WEEKLY_RETRAIN", "MANUAL_RETRAIN"}
# Field feedback is stored immediately; it only reaches the model at the next (weekly) retrain.
ACK_ONLY_JOBS = {"FEEDBACK_RETRAIN"}
SCHEDULE_CHECK_SECONDS = 600
RECLAIM_IDLE_MS = 15 * 60 * 1000   # a job pending this long (crashed/failed consumer) is retried
MAX_DELIVERIES = 3                 # after this many attempts a job is dead-lettered (ACKed + logged)
SCHEDULE_LOCK_KEY = "phasor:ml:weekly_retrain_lock"


async def _last_trained_at() -> datetime | None:
    async with AsyncSessionLocal() as db:
        return (await db.execute(text("SELECT MAX(trained_at) FROM model_registry_runs"))).scalar()


async def maybe_schedule_weekly_retrain() -> None:
    """P7.0 weekly retrain: enqueue once per interval across all workers (Redis SET NX lock)."""
    last = await _last_trained_at()
    interval = timedelta(days=settings.RISK_RETRAIN_INTERVAL_DAYS)
    if last is not None and datetime.now(UTC) - last < interval:
        return
    r = await redis_manager.connect()
    if await r.set(SCHEDULE_LOCK_KEY, "1", nx=True, ex=int(interval.total_seconds() // 2)):
        msg_id = await redis_manager.enqueue_ml_job("WEEKLY_RETRAIN", {"reason": "schedule", "last_trained_at": str(last)})
        logger.info("Scheduled weekly retrain job %s (last trained %s)", msg_id, last)


async def _auto_triage() -> None:
    """Best effort: a triage failure must not fail (and re-run) the scoring/retrain job that preceded it."""
    from app.modules.agent_orchestrator.service import agent_orchestrator

    try:
        started = await agent_orchestrator.auto_triage()
    except Exception:
        logger.exception("Auto-triage failed (scoring result is kept)")
        return
    if started:
        logger.info("Auto-triage (risk >= %.0f): %s", settings.AGENT_TRIAGE_RISK_THRESHOLD, started)


def _payload(fields: dict[str, str]) -> dict:
    try:
        data = json.loads(fields.get("payload") or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


async def handle_job(job_type: str, payload: dict | None = None) -> None:
    payload = payload or {}
    if job_type in ACK_ONLY_JOBS:
        logger.info("Field ground-truth label recorded; consumed at next weekly retrain")
        return
    if job_type in RETRAIN_JOBS:
        res = await retrain_and_rescore(trigger_source=job_type)
        logger.info("Retrained %s and rescored %d DTs", res.get("model_version"), res.get("scored_count", 0))
    else:
        sub = payload.get("subdivision_code")
        await RiskScoringService.score_batch(subdivision_code=sub if isinstance(sub, str) else None, trigger_source=job_type[:24])
    await _auto_triage()


async def _process(r, stream: str, group: str, msg_id: str, fields: dict[str, str]) -> None:
    job_type = fields.get("job_type", "UNKNOWN")
    logger.info("Processing ML stream job %s (%s)", msg_id, job_type)
    try:
        await handle_job(job_type, _payload(fields))
    except Exception as exc:
        # Left un-ACKed: reclaimed after RECLAIM_IDLE_MS and retried up to MAX_DELIVERIES times.
        logger.exception("Failed job %s: %s", msg_id, exc)
        return
    await r.xack(stream, group, msg_id)
    logger.info("Completed & ACKed job %s", msg_id)


async def reclaim_stale_jobs(r, stream: str, group: str, consumer: str) -> None:
    """Retry jobs whose consumer failed or died; dead-letter after MAX_DELIVERIES attempts."""
    pending = await r.xpending_range(stream, group, min="-", max="+", count=50, idle=RECLAIM_IDLE_MS)
    for p in pending:
        msg_id = p["message_id"]
        if p["times_delivered"] >= MAX_DELIVERIES:
            await r.xack(stream, group, msg_id)
            logger.error("Dead-lettered ML job %s after %d deliveries", msg_id, p["times_delivered"])
            continue
        claimed = await r.xclaim(stream, group, consumer, min_idle_time=RECLAIM_IDLE_MS, message_ids=[msg_id])
        for cid, fields in claimed:
            if fields:
                await _process(r, stream, group, cid, fields)


async def run_worker() -> None:
    r = await redis_manager.connect()
    stream = redis_manager.ML_STREAM_KEY
    group = redis_manager.ML_CONSUMER_GROUP
    consumer_name = f"worker-{socket.gethostname()}"

    try:
        await r.xgroup_create(name=stream, groupname=group, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise

    logger.info("PHASOR ML Worker listening on Redis Stream '%s' (group=%s)", stream, group)
    next_schedule_check = 0.0

    while True:
        try:
            if time.monotonic() >= next_schedule_check:
                next_schedule_check = time.monotonic() + SCHEDULE_CHECK_SECONDS
                await maybe_schedule_weekly_retrain()
                await reclaim_stale_jobs(r, stream, group, consumer_name)

            messages = await r.xreadgroup(
                groupname=group,
                consumername=consumer_name,
                streams={stream: ">"},
                count=5,
                block=2000,  # must stay below redis-py socket_timeout (5 s default in redis-py 8)
            )
            if not messages:
                continue

            for _, entries in messages:
                for msg_id, fields in entries:
                    await _process(r, stream, group, msg_id, fields)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Worker loop error: %s", exc)
            await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(run_worker())
