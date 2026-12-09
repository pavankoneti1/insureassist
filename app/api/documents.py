"""Upload policy PDFs and check their ingestion status. Every call needs an API key."""
import logging
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.logging import request_id_var
from app.core.rate_limit import general_limit
from app.db.models import Document, DocumentStatus, ExtractionStatus, Policy
from app.db.session import get_session
from app.ingestion import lifecycle, queue, storage
from app.ingestion.schemas import Exclusion, WaitingPeriod

BYTES_PER_MB = 1024 * 1024
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(general_limit)])

Database = Annotated[AsyncSession, Depends(get_session)]
AppSettings = Annotated[Settings, Depends(get_settings)]


class DocumentResponse(BaseModel):
    """What a caller may see about a document."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: uuid.UUID = Field(validation_alias="id")
    filename: str
    status: DocumentStatus
    page_count: int | None
    error_message: str | None
    created_at: datetime


async def find_by_hash(database: AsyncSession, file_hash: str) -> Document | None:
    """Return the document with this content, if it was uploaded before."""
    return await database.scalar(select(Document).where(Document.file_hash == file_hash))


async def register_document(
    database: AsyncSession, file_hash: str, filename: str
) -> tuple[Document, bool]:
    """Return the document for this content and whether it was created now."""
    existing = await find_by_hash(database, file_hash)
    if existing is not None:
        return existing, False

    document = Document(filename=filename, file_hash=file_hash)
    database.add(document)
    try:
        await database.commit()
    except IntegrityError:
        # Another request saved the same file between our check and our insert.
        await database.rollback()
        existing = await find_by_hash(database, file_hash)
        if existing is None:
            raise
        return existing, False
    return document, True


async def send_to_worker(document_id: uuid.UUID) -> None:
    """Queue the document, or answer 503 so the user knows to upload it again."""
    try:
        # Publishing is blocking network work, so it runs in a thread.
        await run_in_threadpool(queue.enqueue_ingestion, document_id, request_id_var.get())
    except queue.QueueUnavailableError as error:
        logger.warning("could not queue document", extra={"document_id": str(document_id)})
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The file was saved but could not be queued. Upload it again to retry.",
        ) from error


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        200: {"model": DocumentResponse, "description": "This file was already uploaded"},
        413: {"description": "The file is too large"},
        415: {"description": "The file is not a PDF"},
        503: {"description": "Saved, but the job queue is unreachable"},
    },
)
async def upload_document(
    file: UploadFile, response: Response, database: Database, settings: AppSettings
) -> DocumentResponse:
    """Save a PDF, register it and queue it. The same content is only registered once.

    Uploading an unfinished document again re-sends its job.
    """
    try:
        # Disk work is blocking, so it runs in a thread and other requests keep being served.
        stored = await run_in_threadpool(
            storage.save_pdf,
            file.file,
            settings.upload_dir,
            settings.max_upload_mb * BYTES_PER_MB,
        )
    except storage.FileTooLargeError as error:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"The file is larger than {settings.max_upload_mb} MB.",
        ) from error
    except storage.InvalidPdfError as error:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(error)) from error

    document, created = await register_document(
        database, stored.file_hash, storage.clean_filename(file.filename)
    )
    # The row is committed before the job is sent, so the worker always finds it.
    if created or lifecycle.needs_job(document, datetime.now(UTC)):
        await send_to_worker(document.id)
    if not created:
        response.status_code = status.HTTP_200_OK
    return DocumentResponse.model_validate(document)


@router.get("")
async def list_documents(
    database: Database,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DocumentResponse]:
    """Return uploaded documents, newest first."""
    statement = (
        select(Document)
        # The ID breaks ties, so pages never overlap.
        .order_by(Document.created_at.desc(), Document.id)
        .limit(limit)
        .offset(offset)
    )
    documents = (await database.scalars(statement)).all()
    return [DocumentResponse.model_validate(document) for document in documents]


@router.get("/{document_id}", responses={404: {"description": "No such document"}})
async def get_document(document_id: uuid.UUID, database: Database) -> DocumentResponse:
    """Return a document's current ingestion status."""
    document = await database.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return DocumentResponse.model_validate(document)


class PolicySummaryResponse(BaseModel):
    """The key facts of a policy, or how far their extraction has got."""

    model_config = ConfigDict(from_attributes=True)

    extraction_status: ExtractionStatus
    # Why the summary is waiting or failed. Always our own wording, never a raw error.
    error_message: str | None = None
    # When a waiting summary will be tried again.
    retry_after: datetime | None = None
    # The facts stay empty until the status is "done".
    policy_number: str | None = None
    insurer: str | None = None
    sum_insured: str | None = None
    waiting_periods: list[WaitingPeriod] | None = None
    exclusions: list[Exclusion] | None = None


@router.get(
    "/{document_id}/summary",
    responses={404: {"description": "No such document"}},
)
async def get_policy_summary(document_id: uuid.UUID, database: Database) -> PolicySummaryResponse:
    """Return a document's extracted policy facts, or the status of their extraction."""
    policy = await database.scalar(select(Policy).where(Policy.document_id == document_id))
    if policy is not None:
        return PolicySummaryResponse.model_validate(policy)
    # No row yet: the document is still being ingested, or the worker has not noticed it.
    if await database.get(Document, document_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return PolicySummaryResponse(extraction_status=ExtractionStatus.PENDING)
