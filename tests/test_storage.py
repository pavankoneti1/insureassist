"""Tests for validating and saving uploaded PDFs."""
import hashlib
import io
from pathlib import Path

import pytest

from app.ingestion import storage

PDF = b"%PDF-1.7\nsample policy"


def test_pdf_is_saved_under_its_hash(tmp_path: Path) -> None:
    """The file name comes from the contents, never from the uploader."""
    stored = storage.save_pdf(io.BytesIO(PDF), tmp_path / "uploads", max_bytes=1000)

    assert stored.file_hash == hashlib.sha256(PDF).hexdigest()
    assert stored.path == tmp_path / "uploads" / f"{stored.file_hash}.pdf"
    assert stored.path.read_bytes() == PDF


def test_same_content_is_stored_once(tmp_path: Path) -> None:
    """Saving twice leaves one file."""
    first = storage.save_pdf(io.BytesIO(PDF), tmp_path, max_bytes=1000)
    second = storage.save_pdf(io.BytesIO(PDF), tmp_path, max_bytes=1000)

    assert first == second
    assert list(tmp_path.iterdir()) == [first.path]


def test_large_pdf_is_read_in_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file spanning many blocks is saved and hashed correctly."""
    monkeypatch.setattr(storage, "READ_BLOCK_BYTES", 8)

    stored = storage.save_pdf(io.BytesIO(PDF), tmp_path, max_bytes=1000)

    assert stored.path.read_bytes() == PDF
    assert stored.file_hash == hashlib.sha256(PDF).hexdigest()


def test_file_at_the_size_limit_is_accepted(tmp_path: Path) -> None:
    """The limit itself is allowed."""
    assert storage.save_pdf(io.BytesIO(PDF), tmp_path, max_bytes=len(PDF)).path.exists()


@pytest.mark.parametrize(
    ("content", "max_bytes", "error"),
    [
        (b"MZ this is a program", 1000, storage.InvalidPdfError),
        (b"", 1000, storage.InvalidPdfError),
        (PDF, len(PDF) - 1, storage.FileTooLargeError),
    ],
)
def test_bad_uploads_are_rejected_and_leave_nothing(
    tmp_path: Path, content: bytes, max_bytes: int, error: type[Exception]
) -> None:
    """Rejected files do not stay on disk."""
    with pytest.raises(error):
        storage.save_pdf(io.BytesIO(content), tmp_path, max_bytes)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("policy.pdf", "policy.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\policy.pdf", "policy.pdf"),
        ("bad\x00\nname.pdf", "badname.pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
        ("folder/", "document.pdf"),
    ],
)
def test_filenames_are_cleaned(given: str | None, expected: str) -> None:
    """Paths and control characters are removed."""
    assert storage.clean_filename(given) == expected


def test_long_filenames_are_shortened() -> None:
    """The name fits the database column."""
    assert len(storage.clean_filename("a" * 400)) == storage.MAX_FILENAME_LENGTH
