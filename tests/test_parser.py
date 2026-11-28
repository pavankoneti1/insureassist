"""Tests for reading PDFs. Small PDFs are generated on the fly."""
from pathlib import Path

import pymupdf
import pytest

from app.ingestion import parser


def make_pdf(path: Path, page_texts: list[str], **save_options: object) -> Path:
    """Write a PDF with one page per text; an empty text gives a blank page."""
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path, **save_options)
    return path


def test_pages_keep_their_order_and_numbers(tmp_path: Path) -> None:
    """Numbering starts at 1 and blank pages are kept, so citations stay correct."""
    path = make_pdf(tmp_path / "a.pdf", ["Definitions", "", "Waiting period"])

    pages = parser.parse_pdf(path, max_pages=10)

    assert pages == [
        parser.Page(1, "Definitions"),
        parser.Page(2, ""),
        parser.Page(3, "Waiting period"),
    ]


def test_page_limit_is_inclusive(tmp_path: Path) -> None:
    """Exactly the maximum number of pages is accepted."""
    path = make_pdf(tmp_path / "a.pdf", ["one", "two"])

    assert len(parser.parse_pdf(path, max_pages=2)) == 2


def test_too_many_pages_are_rejected(tmp_path: Path) -> None:
    """One page over the limit fails with the limit in the message."""
    path = make_pdf(tmp_path / "a.pdf", ["one", "two", "three"])

    with pytest.raises(parser.UnreadablePdfError, match="more than 2 pages"):
        parser.parse_pdf(path, max_pages=2)


def test_image_only_pdf_is_rejected(tmp_path: Path) -> None:
    """A PDF with no text on any page cannot be searched."""
    path = make_pdf(tmp_path / "scan.pdf", ["", ""])

    with pytest.raises(parser.UnreadablePdfError, match="scanned"):
        parser.parse_pdf(path, max_pages=10)


def test_password_protected_pdf_is_rejected(tmp_path: Path) -> None:
    """Encrypted files cannot be read."""
    path = make_pdf(
        tmp_path / "locked.pdf",
        ["secret"],
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )

    with pytest.raises(parser.UnreadablePdfError, match="password"):
        parser.parse_pdf(path, max_pages=10)


def test_damaged_pdf_is_rejected(tmp_path: Path) -> None:
    """A file with a PDF signature but broken contents fails cleanly."""
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not really a pdf")

    with pytest.raises(parser.UnreadablePdfError):
        parser.parse_pdf(path, max_pages=10)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    """The message tells the user to upload again."""
    with pytest.raises(parser.UnreadablePdfError, match="upload it again"):
        parser.parse_pdf(tmp_path / "gone.pdf", max_pages=10)


def test_clean_text_removes_null_characters() -> None:
    """Postgres rejects null characters in text."""
    assert parser.clean_text("  clause\x00 4.2 \n") == "clause 4.2"
