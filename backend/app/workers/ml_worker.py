import asyncio
import logging
import socket

from redis.exceptions import ResponseError

from app.db.redis_client import redis_manager
from app.modules.risk_ml.service import RiskScoringService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] ml_worker: %(message)s")
logger = logging.getLogger(__name__)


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

    while True:
        try:
            messages = await r.xreadgroup(
                groupname=group,
                consumername=consumer_name,
                streams={stream: ">"},
                count=5,
                block=5000,
            )
            if not messages:
                continue

            for _, entries in messages:
                for msg_id, fields in entries:
                    job_type = fields.get("job_type", "UNKNOWN")
                    logger.info("Processing ML stream job %s (%s)", msg_id, job_type)
                    try:
                        await RiskScoringService.score_batch(trigger_source=job_type)
                        await r.xack(stream, group, msg_id)
                        logger.info("Completed & ACKed job %s", msg_id)
                    except Exception as exc:
                        logger.exception("Failed job %s: %s", msg_id, exc)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.exception("Worker loop error: %s", exc)
            await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(run_worker())
