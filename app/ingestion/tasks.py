"""Background tasks run by the Celery worker."""
import asyncio
import logging
import uuid

from celery import Task
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.logging import request_id_var
from app.db import session
from app.ingestion import chunker, lifecycle, parser, queue, storage, summaries, tokenizer
from app.ingestion.queue import INGEST_TASK_NAME, SWEEP_TASK_NAME
from app.rag import embeddings
from worker.celery_app import celery_app

MAX_RETRIES = 3
# Waits 30, 60 and then 120 seconds, giving a restarting service time to come back.
FIRST_RETRY_DELAY_SECONDS = 30
NO_TEXT_REASON = "No searchable text was found in the PDF."
GAVE_UP_REASON = "Processing failed. Upload the file again to retry."
# How often the worker looks for summaries to retry. A new document does not wait for this:
# its upload requests a sweep at once. The tick covers retries and lost requests.
SWEEP_INTERVAL_SECONDS = 30 * 60

celery_app.conf.beat_schedule = {
    "extract-due-summaries": {
        "task": SWEEP_TASK_NAME,
        "schedule": SWEEP_INTERVAL_SECONDS,
        # A tick that waited in the queue longer than an interval is stale: the next one is due.
        "options": {"expires": SWEEP_INTERVAL_SECONDS},
    }
}

logger = logging.getLogger(__name__)


def read_chunks(
    file_hash: str, settings: Settings, max_tokens: int = chunker.MAX_TOKENS
) -> tuple[list[parser.Page], list[chunker.Chunk], set[str]]:
    """Read the stored PDF and cut it into chunks of at most `max_tokens` tokens."""
    path = storage.pdf_path(settings.upload_dir, file_hash)
    pages = parser.parse_pdf(path, settings.max_pdf_pages)
    count_tokens = tokenizer.load_token_counter(settings.embedding_model_dir / "tokenizer.json")
    chunks, removed_lines = chunker.chunk_pages(pages, count_tokens, max_tokens)
    return pages, chunks, removed_lines


async def ingest(
    database: AsyncSession,
    document_id: uuid.UUID,
    job_id: str,
    max_tokens: int = chunker.MAX_TOKENS,
) -> None:
    """Claim a document, then read, chunk, embed and save it.

    `max_tokens` is the chunk size. Only the chunk-size experiment changes it.
    """
    details = {"document_id": str(document_id)}
    file_hash = await lifecycle.claim_document(database, document_id, job_id)
    if file_hash is None:
        logger.info("document skipped", extra=details)
        return
    logger.info("document claimed", extra=details)

    settings = get_settings()
    # The work below is CPU-heavy and blocking, which is fine here: a worker process
    # handles one job at a time.
    try:
        pages, chunks, removed_lines = read_chunks(file_hash, settings, max_tokens)
    except parser.UnreadablePdfError as error:
        # Retrying cannot fix the file, so the document is failed with the reason.
        await lifecycle.mark_failed(database, document_id, str(error))
        logger.warning("document failed", extra=details | {"reason": str(error)})
        return

    await lifecycle.record_page_count(database, document_id, len(pages))
    logger.info(
        "document chunked",
        extra=details
        | {"pages": len(pages), "chunks": len(chunks), "removed_lines": len(removed_lines)},
    )
    if not chunks:
        await lifecycle.mark_failed(database, document_id, NO_TEXT_REASON)
        return

    texts = [embeddings.passage_text(chunk.section_heading, chunk.content) for chunk in chunks]
    vectors = embeddings.embed_passages(texts, settings.embedding_model_dir)
    await lifecycle.save_chunks(database, document_id, chunks, vectors)
    logger.info("document ready", extra=details | {"chunks": len(chunks)})


async def process_document(document_id: uuid.UUID, job_id: str) -> None:
    """Run ingestion with its own database connections."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            await ingest(database, document_id, job_id)
    finally:
        # Each task runs in a new event loop, and database connections cannot move between loops.
        await session.close_engine()


async def give_up(document_id: uuid.UUID, job_id: str) -> None:
    """Record that every attempt failed."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            await lifecycle.mark_gave_up(database, document_id, job_id, GAVE_UP_REASON)
    finally:
        await session.close_engine()


async def process_sweep() -> None:
    """Extract the due summaries with their own database connections."""
    try:
        async with AsyncSession(session.get_engine()) as database:
            await summaries.run_sweep(database, get_settings())
    finally:
        await session.close_engine()


def request_summary_sweep() -> None:
    """Ask for a sweep now. If the queue is down, the next scheduled sweep does the work."""
    try:
        queue.enqueue_summary_sweep()
    except queue.QueueUnavailableError:
        logger.warning("could not request a summary sweep")


@celery_app.task(name=SWEEP_TASK_NAME)
def sweep_policy_summaries() -> None:
    """Celery entry point. No retries: the schedule brings the next try."""
    asyncio.run(process_sweep())


@celery_app.task(name=INGEST_TASK_NAME, bind=True, max_retries=MAX_RETRIES)
def ingest_document(task: Task, document_id: str, request_id: str | None = None) -> None:
    """Celery entry point. Temporary failures are retried, waiting longer each time."""
    token = request_id_var.set(request_id)
    document_uuid, job_id = uuid.UUID(document_id), task.request.id
    try:
        asyncio.run(process_document(document_uuid, job_id))
    except Exception as error:
        # Unreadable files are handled above, so anything arriving here may be temporary.
        details = {"document_id": document_id, "error": type(error).__name__}
        if task.request.retries >= MAX_RETRIES:
            logger.exception("ingestion gave up", extra=details)
            asyncio.run(give_up(document_uuid, job_id))
            return
        delay = FIRST_RETRY_DELAY_SECONDS * 2**task.request.retries
        logger.warning("ingestion will retry", extra=details | {"retry_in_seconds": delay})
        raise task.retry(exc=error, countdown=delay) from error
    else:
        # Outside the try: a problem asking for the sweep must not retry a finished ingestion.
        request_summary_sweep()
    finally:
        request_id_var.reset(token)
