"""A document's status changes: when it may be queued or claimed, and how it ends."""
import uuid
from datetime import datetime, timedelta

from sqlalchemy import and_, delete, func, insert, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Document, DocumentStatus
from app.ingestion import chunker

# A document unchanged in "processing" for this long is assumed to have lost its worker.
# It must stay longer than the slowest normal ingestion, including its retries.
STALE_AFTER = timedelta(minutes=15)
WAITING_STATUSES = (DocumentStatus.QUEUED, DocumentStatus.FAILED)


def needs_job(document: Document, now: datetime) -> bool:
    """Say whether uploading this document again should send a new job."""
    if document.status in WAITING_STATUSES:
        return True
    is_processing = document.status == DocumentStatus.PROCESSING
    return is_processing and document.updated_at < now - STALE_AFTER


async def claim_document(database: AsyncSession, document_id: uuid.UUID, job_id: str) -> str | None:
    """Mark a document as processing for this job, unless another job holds it.

    Returns the document's file hash on success, otherwise None. The check and the
    change are one UPDATE, so two jobs can never both succeed.
    """
    is_waiting = Document.status.in_(WAITING_STATUSES)
    is_processing = Document.status == DocumentStatus.PROCESSING
    is_stale = and_(is_processing, Document.updated_at < func.now() - STALE_AFTER)
    # A retry keeps its job ID, so it can continue what its earlier attempt started.
    is_own_retry = and_(is_processing, Document.claimed_by == job_id)
    statement = (
        update(Document)
        .where(Document.id == document_id, or_(is_waiting, is_stale, is_own_retry))
        .values(
            status=DocumentStatus.PROCESSING,
            claimed_by=job_id,
            error_message=None,
            updated_at=func.now(),
        )
        .returning(Document.file_hash)
    )
    file_hash = (await database.execute(statement)).scalar_one_or_none()
    await database.commit()
    return file_hash


async def update_document(database: AsyncSession, document_id: uuid.UUID, **values: object) -> None:
    """Change one document and save."""
    await database.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(**values, updated_at=func.now())
    )
    await database.commit()


async def record_page_count(database: AsyncSession, document_id: uuid.UUID, pages: int) -> None:
    """Save how many pages the PDF has."""
    await update_document(database, document_id, page_count=pages)


async def mark_failed(database: AsyncSession, document_id: uuid.UUID, reason: str) -> None:
    """End ingestion with a reason the user can read."""
    await update_document(database, document_id, status=DocumentStatus.FAILED, error_message=reason)


async def mark_gave_up(
    database: AsyncSession, document_id: uuid.UUID, job_id: str, reason: str
) -> None:
    """Fail a document after the last retry, without touching another job's work."""
    await database.execute(
        update(Document)
        .where(
            Document.id == document_id,
            Document.status != DocumentStatus.READY,
            or_(Document.claimed_by.is_(None), Document.claimed_by == job_id),
        )
        .values(status=DocumentStatus.FAILED, error_message=reason, updated_at=func.now())
    )
    await database.commit()


async def save_chunks(
    database: AsyncSession,
    document_id: uuid.UUID,
    chunks: list[chunker.Chunk],
    vectors: list[list[float]],
) -> None:
    """Replace the document's chunks and mark it ready, all in one transaction.

    Either everything is saved or nothing is, and running it again gives the same result.
    """
    rows = [
        {
            "document_id": document_id,
            "chunk_index": chunk.index,
            "page_number": chunk.page_start,
            "page_end": chunk.page_end,
            "section_heading": chunk.section_heading,
            "content": chunk.content,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    await database.execute(delete(Chunk).where(Chunk.document_id == document_id))
    # One bulk insert instead of one round trip per chunk.
    await database.execute(insert(Chunk), rows)
    await update_document(
        database, document_id, status=DocumentStatus.READY, error_message=None
    )
