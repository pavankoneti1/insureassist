"""Background tasks run by the Celery worker."""
import asyncio
import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import request_id_var
from app.db import session
from app.ingestion import chunker, lifecycle, parser, storage, tokenizer
from app.ingestion.queue import INGEST_TASK_NAME
from worker.celery_app import celery_app

logger = logging.getLogger(__name__)


async def ingest(database: AsyncSession, document_id: uuid.UUID) -> None:
    """Claim a document, read it and chunk it. Embedding and saving are added in slice 5."""
    details = {"document_id": str(document_id)}
    file_hash = await lifecycle.claim_document(database, document_id)
    if file_hash is None:
        logger.info("document skipped", extra=details)
        return
    logger.info("document claimed", extra=details)

    settings = get_settings()
    path = storage.pdf_path(settings.upload_dir, file_hash)
    try:
        # CPU-heavy and blocking, which is fine here: a worker process handles one job at a time.
        pages = parser.parse_pdf(path, settings.max_pdf_pages)
    except parser.UnreadablePdfError as error:
        # Retrying cannot fix the file, so the document is failed with the reason.
        await lifecycle.mark_failed(database, document_id, str(error))
        logger.warning("document failed", extra=details | {"reason": str(error)})
        return

    await lifecycle.record_page_count(database, document_id, len(pages))
    logger.info(
        "document parsed",
        extra=details
        | {
            "pages": len(pages),
            "empty_pages": sum(not page.text for page in pages),
            "characters": sum(len(page.text) for page in pages),
        },
    )

    chunks, removed_lines = chunker.chunk_pages(
        pages, tokenizer.load_token_counter(settings.tokenizer_path)
    )
    logger.info(
        "document chunked",
        extra=details | {"chunks": len(chunks), "removed_lines": len(removed_lines)},
    )


async def process_document(document_id: uuid.UUID) -> None:
    """Run ingestion with its own database connections."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            await ingest(database, document_id)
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
