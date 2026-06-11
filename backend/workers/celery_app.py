"""
Celery Worker Application
==========================
Handles async simulation jobs, model training tasks, and data collection.
"""
from celery import Celery
from core.config import settings
import structlog
import time

logger = structlog.get_logger(__name__)

celery_app = Celery(
    "npus",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_routes={
        "workers.tasks.run_simulation": {"queue": "simulations"},
        "workers.tasks.collect_data": {"queue": "data"},
        "workers.tasks.train_model": {"queue": "training"},
    },
)
