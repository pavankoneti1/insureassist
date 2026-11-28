"""Celery entry point.  Run:  celery -A worker.celery_app worker"""
from celery import Celery
from celery.signals import setup_logging

from app.core.config import get_settings
from app.core.logging import configure_logging

REDIS_TIMEOUT_SECONDS = 5

celery_app = Celery(
    "insureassist",
    broker=get_settings().redis_url.get_secret_value(),
    include=["app.ingestion.tasks"],
)
celery_app.conf.update(
    # Only plain JSON is accepted: other formats can execute code while being decoded.
    task_serializer="json",
    accept_content=["json"],
    # Postgres holds each document's status, so Celery does not need to store results.
    task_ignore_result=True,
    # A job is removed from the queue after it finishes, not when it is picked up.
    task_acks_late=True,
    # Each worker process reserves one job at a time, so long jobs do not hoard others.
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "socket_connect_timeout": REDIS_TIMEOUT_SECONDS,
        "socket_timeout": REDIS_TIMEOUT_SECONDS,
    },
)


@setup_logging.connect
def use_json_logging(**_: object) -> None:
    """Make the worker log in the same JSON format as the API."""
    configure_logging(get_settings().log_level)
