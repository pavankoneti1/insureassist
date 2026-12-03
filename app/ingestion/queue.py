"""Send ingestion jobs to the worker through Redis."""
import uuid

from kombu.exceptions import OperationalError

from worker.celery_app import celery_app

INGEST_TASK_NAME = "ingestion.ingest_document"
SWEEP_TASK_NAME = "ingestion.sweep_policy_summaries"
# Give up quickly: a user is waiting for the upload reply.
PUBLISH_RETRY_POLICY = {
    "max_retries": 2,
    "interval_start": 0.2,
    "interval_step": 0.2,
    "interval_max": 0.5,
}


class QueueUnavailableError(RuntimeError):
    """The job could not be handed to the queue."""


def enqueue_ingestion(document_id: uuid.UUID, request_id: str | None) -> None:
    """Queue one document. Only IDs travel through Redis, never the file.

    The request ID goes along, so the worker's logs can be matched to the upload.
    """
    try:
        celery_app.send_task(
            INGEST_TASK_NAME,
            args=[str(document_id)],
            kwargs={"request_id": request_id},
            retry=True,
            retry_policy=PUBLISH_RETRY_POLICY,
        )
    except OperationalError as error:
        raise QueueUnavailableError("The job queue is unreachable.") from error


def enqueue_summary_sweep() -> None:
    """Ask the worker to extract summaries that are due, such as one for a new document."""
    try:
        celery_app.send_task(SWEEP_TASK_NAME, retry=True, retry_policy=PUBLISH_RETRY_POLICY)
    except OperationalError as error:
        raise QueueUnavailableError("The job queue is unreachable.") from error
