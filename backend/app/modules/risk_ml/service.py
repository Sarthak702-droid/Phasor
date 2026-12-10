import asyncio
import multiprocessing
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.dsa.priority_ranker import DispatchPriorityRanker
from app.db.models import ModelRegistryRun, RiskPrediction
from app.db.redis_client import redis_manager
from app.db.session import SyncSessionLocal
from app.modules.nlp.signals import persist_pending_signals
from app.modules.risk_ml.features import extract_feature_dataframe
from app.modules.risk_ml.predictor import RiskPredictor
from app.modules.risk_ml.trainer import train_all

settings = get_settings()

_ml_process_pool: ProcessPoolExecutor | None = None


def get_ml_process_pool() -> ProcessPoolExecutor:
    global _ml_process_pool
    if _ml_process_pool is None:
        _ml_process_pool = ProcessPoolExecutor(
            max_workers=2,
            mp_context=multiprocessing.get_context("spawn"),
        )
    return _ml_process_pool


def shutdown_ml_process_pool() -> None:
    global _ml_process_pool
    if _ml_process_pool is not None:
        _ml_process_pool.shutdown(wait=False, cancel_futures=True)
        _ml_process_pool = None


def _run_ml_scoring_in_process(
    subdivision_code: str | None = None,
    trigger_source: str = "BATCH_ML",
) -> dict[str, Any]:
    """
    Top-level picklable entrypoint executed inside ProcessPoolExecutor to bypass the GIL:
    NLP backfill -> physics features -> trained risk bundle -> TreeSHAP -> persisted snapshots.
    """
    with SyncSessionLocal() as sync_db:
        parsed_notes = persist_pending_signals(sync_db)
        df = extract_feature_dataframe(sync_db, subdivision_code=subdivision_code)
        if df.empty:
            return {"scored_count": 0, "subdivisions": [], "metrics": {}, "queue_rows": []}

        metrics: dict[str, Any] = {}
        if not RiskPredictor.bundle_exists():
            metrics = train_all(sync_db)
        predictor = RiskPredictor.load_latest()
        results = predictor.predict(df)
        model_ver = predictor.version
        meta = df.set_index("dt_id")

        by_subdiv: dict[str, list[tuple[float, Any]]] = {}
        for item in results:
            row = meta.loc[item.dt_id]
            avoided = round(float(row["replacement_cost_inr"]) * (0.45 + 0.55 * item.prob_30d), 2)
            comp = DispatchPriorityRanker.compute_composite_score(
                prob_30d=item.prob_30d,
                est_avoided_cost_inr=avoided,
                criticality_weight=float(row["criticality_weight"]),
            )
            by_subdiv.setdefault(str(row["subdivision_code"]), []).append((comp, avoided, item))

        # Serialise the is_latest flip + insert across API process-pool workers and the ML worker;
        # otherwise two concurrent runs collide on uq_risk_latest_dt and one rolls back.
        sync_db.execute(text("SELECT pg_advisory_xact_lock(hashtext('phasor_risk_scoring'))"))
        sync_db.execute(
            text(
                "UPDATE risk_predictions SET is_latest = FALSE "
                "WHERE dt_id = ANY(CAST(:ids AS uuid[])) AND is_latest = TRUE"
            ),
            {"ids": [r.dt_id for r in results]},
        )

        now_ts = datetime.now(UTC)
        queue_rows: list[dict[str, Any]] = []
        for subdiv, entries in by_subdiv.items():
            entries.sort(key=lambda x: (x[0], x[2].prob_30d), reverse=True)
            for rank, (comp, avoided, item) in enumerate(entries, start=1):
                sync_db.add(
                    RiskPrediction(
                        dt_id=uuid.UUID(item.dt_id),
                        model_version=model_ver,
                        scored_at=now_ts,
                        prob_30d=item.prob_30d,
                        prob_60d=item.prob_60d,
                        prob_90d=item.prob_90d,
                        rul_days_p50=float(item.estimated_days_to_failure),
                        composite_priority_score=comp,
                        risk_band=item.risk_band,
                        subdivision_rank=rank,
                        shap_drivers=item.shap_explanations,
                        feature_snapshot=item.feature_snapshot,
                        est_avoided_cost_inr=avoided,
                        trigger_source=trigger_source,
                        is_latest=True,
                        risk_score=item.risk_score,
                        risk_tier=item.risk_tier,
                        hazard_ratio=item.hazard_ratio,
                        estimated_days_to_failure=item.estimated_days_to_failure,
                        anomaly_flag=item.anomaly_flag,
                        anomaly_score=item.anomaly_score,
                    )
                )
                queue_rows.append(
                    {
                        "dt_id": item.dt_id,
                        "dt_code": str(meta.loc[item.dt_id]["dt_code"]),
                        "subdivision_code": subdiv,
                        "risk_score": item.risk_score,
                        "risk_tier": item.risk_tier,
                        "prob_30d": item.prob_30d,
                        "days_to_failure": item.estimated_days_to_failure,
                        "hazard_ratio": item.hazard_ratio,
                        "anomaly_flag": item.anomaly_flag,
                        "top_driver": item.top_driver,
                        "model_version": model_ver,
                        "scored_at": now_ts.isoformat(),
                    }
                )

        sync_db.commit()
        return {
            "scored_count": len(results),
            "subdivisions": list(by_subdiv.keys()),
            "model_version": model_ver,
            "parsed_new_notes": parsed_notes,
            "metrics": metrics,
            "queue_rows": queue_rows,
        }


class RiskScoringService:
    @staticmethod
    def _run_sync_scoring(
        subdivision_code: str | None = None,
        trigger_source: str = "BATCH_ML",
    ) -> dict[str, Any]:
        return _run_ml_scoring_in_process(subdivision_code=subdivision_code, trigger_source=trigger_source)

    @classmethod
    async def score_batch(
        cls,
        subdivision_code: str | None = None,
        trigger_source: str = "BATCH_ML",
    ) -> dict[str, Any]:
        """Offloads CPU-heavy LightGBM + CoxPH + SHAP to ProcessPoolExecutor to never block asyncio."""
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            get_ml_process_pool(),
            _run_ml_scoring_in_process,
            subdivision_code,
            trigger_source,
        )
        for subdiv in res.get("subdivisions", []):
            await redis_manager.invalidate_subdivision_queue(subdiv)
        queue_rows = res.pop("queue_rows", [])
        await redis_manager.sync_priority_queue(queue_rows, replace=subdivision_code is None)
        return res

    @staticmethod
    async def get_latest_benchmarks(db: AsyncSession) -> list[dict[str, Any]]:
        rows = (
            await db.execute(
                select(ModelRegistryRun).order_by(desc(ModelRegistryRun.trained_at)).limit(10)
            )
        ).scalars().all()
        return [
            {
                "run_id": r.run_id,
                "model_version": r.model_version,
                "trained_at": r.trained_at,
                "sample_count": r.sample_count,
                "failure_events_count": r.failure_events_count,
                "censored_ratio": r.censored_ratio,
                "recall_at_top_10_pct": r.recall_at_top_10_pct,
                "baseline_age_recall_at_10_pct": r.baseline_age_recall_at_10_pct,
                "lift_at_10_pct": r.lift_at_10_pct,
                "concordance_index": r.concordance_index,
                "roc_auc_30d": r.roc_auc_30d,
            }
            for r in rows
        ]


def _run_retrain_in_process(trigger_source: str = "WEEKLY_RETRAIN") -> dict[str, Any]:
    """P7.0 closed loop: retrain on simulated fleet + accumulated field ground truth, then rescore."""
    with SyncSessionLocal() as sync_db:
        metrics = train_all(sync_db)
    scored = _run_ml_scoring_in_process(None, trigger_source)
    scored["metrics"] = metrics
    return scored


async def retrain_and_rescore(trigger_source: str = "WEEKLY_RETRAIN") -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    res = await loop.run_in_executor(get_ml_process_pool(), _run_retrain_in_process, trigger_source)
    await redis_manager.invalidate_subdivision_queue()
    await redis_manager.sync_priority_queue(res.pop("queue_rows", []), replace=True)
    return res
