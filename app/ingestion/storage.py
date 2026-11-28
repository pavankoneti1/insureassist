"""Validate an uploaded PDF and save it to disk."""
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

# Every PDF starts with these bytes. A file name or content type can lie; the contents are checked.
PDF_SIGNATURE = b"%PDF-"
READ_BLOCK_BYTES = 1024 * 1024
MAX_FILENAME_LENGTH = 255
DEFAULT_FILENAME = "document.pdf"


class InvalidPdfError(ValueError):
    """The upload is not a PDF."""


class FileTooLargeError(ValueError):
    """The upload is bigger than the allowed size."""


@dataclass(frozen=True)
class StoredFile:
    """A saved upload."""

    file_hash: str
    path: Path


def clean_filename(filename: str | None) -> str:
    """Return a name that is safe to store and display. It is never used as a path on disk."""
    # Browsers on Windows may send a full path, so both kinds of separator are stripped.
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(character for character in name if character.isprintable()).strip()
    return name[:MAX_FILENAME_LENGTH] or DEFAULT_FILENAME


def pdf_path(upload_dir: Path, file_hash: str) -> Path:
    """Return where the PDF with this content is stored."""
    return upload_dir / f"{file_hash}.pdf"


def save_pdf(source: BinaryIO, upload_dir: Path, max_bytes: int) -> StoredFile:
    """Check and save a PDF, naming it after the SHA-256 of its contents.

    The file is read in blocks, so a large upload is never held in memory at once.
    Raises InvalidPdfError or FileTooLargeError, leaving nothing behind.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    # Written under a temporary name first, so a half-written file never looks complete.
    handle, temporary_name = tempfile.mkstemp(dir=upload_dir, suffix=".part")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as target:
            while block := source.read(READ_BLOCK_BYTES):
                if size == 0 and not block.startswith(PDF_SIGNATURE):
                    raise InvalidPdfError("The file is not a PDF.")
                size += len(block)
                if size > max_bytes:
                    raise FileTooLargeError("The file is too large.")
                digest.update(block)
                target.write(block)
        if size == 0:
            raise InvalidPdfError("The file is empty.")
        final_path = pdf_path(upload_dir, digest.hexdigest())
        temporary_path.replace(final_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return StoredFile(file_hash=digest.hexdigest(), path=final_path)
