import asyncio
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dsa.priority_ranker import DispatchPriorityRanker
from app.db.models import ModelRegistryRun, RiskPrediction
from app.db.redis_client import redis_manager
from app.db.session import SyncSessionLocal
from app.modules.risk_ml.engine import RiskMLEngine
from app.modules.risk_ml.features import extract_feature_dataframe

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
    """Top-level picklable entrypoint executed inside ProcessPoolExecutor to bypass Python GIL."""
    with SyncSessionLocal() as sync_db:
        df = extract_feature_dataframe(sync_db, subdivision_code=subdivision_code)
        if df.empty:
            return {"scored_count": 0, "subdivisions": [], "metrics": {}}

        scored_items, metrics = RiskMLEngine.train_and_score(df)
        model_ver = metrics["model_version"]

        run = ModelRegistryRun(
            model_version=model_ver,
            sample_count=metrics["sample_count"],
            failure_events_count=metrics["failure_events_count"],
            censored_ratio=metrics["censored_ratio"],
            recall_at_top_10_pct=metrics["recall_at_top_10_pct"],
            baseline_age_recall_at_10_pct=metrics["baseline_age_recall_at_10_pct"],
            lift_at_10_pct=metrics["lift_at_10_pct"],
            concordance_index=metrics["concordance_index"],
            roc_auc_30d=metrics["roc_auc_30d"],
            metrics_json=metrics,
            artifact_path=metrics.get("artifact_path"),
        )
        sync_db.add(run)

        by_subdiv: dict[str, list[tuple[float, Any]]] = {}
        crit_map = {str(r["dt_id"]): float(r["criticality_weight"]) for _, r in df.iterrows()}

        for item in scored_items:
            comp = DispatchPriorityRanker.compute_composite_score(
                prob_30d=item.prob_30d,
                est_avoided_cost_inr=item.est_avoided_cost_inr,
                criticality_weight=crit_map.get(item.dt_id, 1.0),
            )
            by_subdiv.setdefault(item.subdivision_code, []).append((comp, item))

        dt_uuid_strs = [s.dt_id for s in scored_items]
        sync_db.execute(
            text(
                "UPDATE risk_predictions SET is_latest = FALSE "
                "WHERE dt_id = ANY(CAST(:ids AS uuid[])) AND is_latest = TRUE"
            ),
            {"ids": dt_uuid_strs},
        )

        now_ts = datetime.now(UTC)
        for subdiv, entries in by_subdiv.items():
            entries.sort(key=lambda x: (x[0], x[1].prob_30d), reverse=True)
            for rank, (comp, item) in enumerate(entries, start=1):
                pred = RiskPrediction(
                    dt_id=uuid.UUID(item.dt_id),
                    model_version=model_ver,
                    scored_at=now_ts,
                    prob_30d=item.prob_30d,
                    prob_60d=item.prob_60d,
                    prob_90d=item.prob_90d,
                    rul_days_p50=item.rul_days_p50,
                    composite_priority_score=comp,
                    risk_band=item.risk_band,
                    subdivision_rank=rank,
                    shap_drivers=item.shap_drivers,
                    feature_snapshot=item.feature_snapshot,
                    est_avoided_cost_inr=item.est_avoided_cost_inr,
                    trigger_source=trigger_source,
                    is_latest=True,
                )
                sync_db.add(pred)

        sync_db.commit()
        return {
            "scored_count": len(scored_items),
            "subdivisions": list(by_subdiv.keys()),
            "metrics": metrics,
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
