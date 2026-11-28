"""A document's status changes: when it may be queued or claimed, and how it ends."""
import uuid
from datetime import datetime, timedelta

from sqlalchemy import and_, func, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentStatus

# A document unchanged in "processing" for this long is assumed to have lost its worker.
# It must stay longer than the slowest normal ingestion.
STALE_AFTER = timedelta(minutes=15)
WAITING_STATUSES = (DocumentStatus.QUEUED, DocumentStatus.FAILED)


def needs_job(document: Document, now: datetime) -> bool:
    """Say whether uploading this document again should send a new job."""
    if document.status in WAITING_STATUSES:
        return True
    is_processing = document.status == DocumentStatus.PROCESSING
    return is_processing and document.updated_at < now - STALE_AFTER


async def claim_document(database: AsyncSession, document_id: uuid.UUID) -> str | None:
    """Mark a document as processing if no other worker holds it.

    Returns the document's file hash on success, otherwise None. The check and the
    change are one UPDATE, so two workers can never both succeed.
    """
    is_waiting = Document.status.in_(WAITING_STATUSES)
    is_stale = and_(
        Document.status == DocumentStatus.PROCESSING,
        Document.updated_at < func.now() - STALE_AFTER,
    )
    statement = (
        update(Document)
        .where(Document.id == document_id, or_(is_waiting, is_stale))
        .values(status=DocumentStatus.PROCESSING, error_message=None, updated_at=func.now())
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
