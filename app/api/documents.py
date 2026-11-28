"""Upload policy PDFs and check their ingestion status.

No authentication yet (planned for Phase 6): the API must only be reachable from this machine.
"""
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db.models import Document, DocumentStatus
from app.db.session import get_session
from app.ingestion import storage

BYTES_PER_MB = 1024 * 1024

router = APIRouter(prefix="/documents", tags=["documents"])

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


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        200: {"model": DocumentResponse, "description": "This file was already uploaded"},
        413: {"description": "The file is too large"},
        415: {"description": "The file is not a PDF"},
    },
)
async def upload_document(
    file: UploadFile, response: Response, database: Database, settings: AppSettings
) -> DocumentResponse:
    """Save a PDF and register it as queued. The same content is only registered once."""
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

    existing = await find_by_hash(database, stored.file_hash)
    if existing is None:
        document = Document(
            filename=storage.clean_filename(file.filename), file_hash=stored.file_hash
        )
        database.add(document)
        try:
            await database.commit()
            return DocumentResponse.model_validate(document)
        except IntegrityError:
            # Another request saved the same file between our check and our insert.
            await database.rollback()
            existing = await find_by_hash(database, stored.file_hash)
            if existing is None:
                raise

    response.status_code = status.HTTP_200_OK
    return DocumentResponse.model_validate(existing)


@router.get("/{document_id}", responses={404: {"description": "No such document"}})
async def get_document(document_id: uuid.UUID, database: Database) -> DocumentResponse:
    """Return a document's current ingestion status."""
    document = await database.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return DocumentResponse.model_validate(document)
