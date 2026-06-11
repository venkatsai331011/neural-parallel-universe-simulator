"""
Celery Tasks
"""
from workers.celery_app import celery_app
from services.counterfactual_engine import (
    CounterfactualRealityEngine,
    Intervention,
    InterventionType,
)
import structlog

logger = structlog.get_logger(__name__)
_cre = CounterfactualRealityEngine()


@celery_app.task(
    bind=True,
    name="workers.tasks.run_simulation",
    max_retries=2,
    soft_time_limit=240,
    time_limit=300,
)
def run_simulation_task(
    self,
    scenario_id: str,
    simulation_id: str,
    intervention_type: str,
    intervention_year: int,
    description: str,
    magnitude: float,
    start_year: int,
    end_year: int,
):
    """Async Celery task for running a CRE simulation."""
    try:
        self.update_state(state="PROGRESS", meta={"progress": 10})
        intervention = Intervention(
            type=InterventionType(intervention_type),
            year=intervention_year,
            description=description,
            magnitude=magnitude,
        )
        self.update_state(state="PROGRESS", meta={"progress": 40})
        timeline = _cre.simulate(intervention, start_year, end_year, scenario_id)
        self.update_state(state="PROGRESS", meta={"progress": 80})
        result = _cre.to_api_response(timeline)
        self.update_state(state="PROGRESS", meta={"progress": 100})
        logger.info("Task simulation complete", simulation_id=simulation_id)
        return {"status": "completed", "result": result}
    except Exception as e:
        logger.error("Task simulation failed", error=str(e), simulation_id=simulation_id)
        raise self.retry(exc=e, countdown=10)


@celery_app.task(name="workers.tasks.collect_data")
def collect_data_task(source: str = "world_bank"):
    """Trigger data collection from external sources."""
    import asyncio
    logger.info("Data collection started", source=source)
    if source == "world_bank":
        from data_pipeline.collectors.world_bank import WorldBankCollector
        async def _run():
            collector = WorldBankCollector()
            return await collector.collect_all()
        asyncio.run(_run())
    return {"status": "completed", "source": source}


@celery_app.task(name="workers.tasks.train_model")
def train_model_task(model_name: str = "temporal_transformer"):
    """Trigger model (re)training."""
    from ml.training.train import TrainingConfig, train_temporal_transformer
    logger.info("Model training started", model=model_name)
    if model_name == "temporal_transformer":
        config = TrainingConfig(epochs=20)
        train_temporal_transformer(config)
    return {"status": "completed", "model": model_name}
