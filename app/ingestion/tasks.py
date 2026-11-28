"""Background tasks run by the Celery worker."""
import asyncio
import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import request_id_var
from app.db import session
from app.ingestion import lifecycle
from app.ingestion.queue import INGEST_TASK_NAME
from worker.celery_app import celery_app

logger = logging.getLogger(__name__)


async def process_document(document_id: uuid.UUID) -> None:
    """Claim a document. Reading, chunking and embedding are added in later slices."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            claimed = await lifecycle.claim_document(database, document_id)
        message = "document claimed" if claimed else "document skipped"
        logger.info(message, extra={"document_id": str(document_id)})
    finally:
        # Each task runs in a new event loop, and database connections cannot move between loops.
        await session.close_engine()


@celery_app.task(name=INGEST_TASK_NAME)
def ingest_document(document_id: str, request_id: str | None = None) -> None:
    """Celery entry point: run the async work and tag its logs with the upload's request ID."""
    token = request_id_var.set(request_id)
    try:
        asyncio.run(process_document(uuid.UUID(document_id)))
    finally:
        request_id_var.reset(token)
